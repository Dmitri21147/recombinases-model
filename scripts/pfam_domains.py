"""Full Pfam-A domain annotation for recombinase enzymes.

Runs on Kaggle CPU: downloads Pfam-A.hmm.gz from EBI, scans all unique
enzyme sequences against the complete Pfam-A library with gathering
thresholds (pyhmmer), then builds 3-segment boundaries
(NTD=PF00239 / RD=PF07508 / ZD=PF13408) with cluster-transfer and
fixed-proportion fallbacks. Outputs enzyme_domains.tsv, pfam_hits.tsv.gz,
pfam_domtblout.txt.gz, qc_summary.json and README.md in the working dir.
"""
import csv
import glob
import gzip
import hashlib
import json
import os
import statistics
import time
import urllib.request
from collections import Counter, defaultdict

PFAM_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz"
RELNOTES_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/relnotes.txt"
FAMILIES = {"PF00239": "NTD", "PF07508": "RD", "PF13408": "ZD"}
WORK = os.environ.get("PFAM_WORKDIR", "/kaggle/working")
CHUNK = 250


def find_file(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input")
    return hits[0]


def load_enzymes(path):
    opener = gzip.open if path.endswith(".gz") else open
    enzymes, names = {}, defaultdict(set)
    with opener(path, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            enzymes[row["enzyme_id"]] = row["protein_seq"].strip().upper().rstrip("*")
            if row.get("enzyme_name"):
                names[row["enzyme_id"]].add(row["enzyme_name"])
    return enzymes, names


def load_clusters(path):
    opener = gzip.open if path.endswith(".gz") else open
    cluster_of = {}
    with opener(path, "rt") as f:
        reader = csv.DictReader(f, delimiter="\t")
        ccol = reader.fieldnames[0]
        for row in reader:
            cluster_of[row["enzyme_id"]] = row[ccol]
    return cluster_of


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"reuse {dest} ({os.path.getsize(dest)} bytes)", flush=True)
        return dest
    print(f"downloading {url}", flush=True)
    t0 = time.time()
    for attempt in range(6):
        try:
            urllib.request.urlretrieve(url, dest)
            break
        except Exception as e:  # noqa: BLE001
            print(f"download attempt {attempt + 1} failed: {e}", flush=True)
            if os.path.exists(dest):
                os.remove(dest)
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))
    print(f"downloaded {os.path.getsize(dest)} bytes in {time.time()-t0:.0f}s", flush=True)
    return dest


def pfam_release():
    try:
        with urllib.request.urlopen(RELNOTES_URL, timeout=60) as r:
            text = r.read().decode("utf-8", "replace")
        for line in text.splitlines()[:40]:
            if line.strip().upper().startswith("RELEASE"):
                return f"Pfam {line.strip().title()}"
        return text.splitlines()[0].strip()
    except Exception as e:  # noqa: BLE001
        return f"unknown (relnotes fetch failed: {e})"


def scan(enzymes, hmm_path, domtbl_path):
    """Return list of hit dicts above gathering thresholds."""
    import pyhmmer
    from pyhmmer import easel, plan7

    print(f"pyhmmer {pyhmmer.__version__}", flush=True)
    alphabet = easel.Alphabet.amino()
    proteins = easel.DigitalSequenceBlock(
        alphabet,
        [easel.TextSequence(name=eid.encode(), sequence=seq).digitize(alphabet)
         for eid, seq in enzymes.items()],
    )
    hits = []
    domtbl_ok = True
    domtbl = gzip.open(domtbl_path, "wb")
    n_hmm = 0
    t0 = time.time()
    with plan7.HMMFile(hmm_path) as hmm_file:
        while True:
            chunk = []
            for _ in range(CHUNK):
                try:
                    hmm = hmm_file.read()
                except (StopIteration, EOFError):
                    hmm = None
                if hmm is None:
                    break
                chunk.append(hmm)
            if not chunk:
                break
            for top_hits in pyhmmer.hmmsearch(chunk, proteins,
                                              bit_cutoffs="gathering", cpus=0):
                n_hmm += 1
                if domtbl_ok:
                    try:
                        top_hits.write(domtbl, format="domains")
                    except Exception as e:  # noqa: BLE001
                        print(f"domtblout write disabled: {e}", flush=True)
                        domtbl_ok = False
                acc = top_hits.query.accession
                acc = acc.decode() if isinstance(acc, bytes) else str(acc)
                acc = acc.split(".")[0]
                name = top_hits.query.name
                name = name.decode() if isinstance(name, bytes) else str(name)
                for hit in top_hits:
                    if not hit.included:
                        continue
                    eid = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
                    for dom in hit.domains:
                        if not dom.included:
                            continue
                        hits.append({
                            "enzyme_id": eid,
                            "pfam_accession": acc,
                            "pfam_name": name,
                            "ali_from": dom.alignment.target_from,
                            "ali_to": dom.alignment.target_to,
                            "env_from": dom.env_from,
                            "env_to": dom.env_to,
                            "evalue": dom.i_evalue,
                            "score": dom.score,
                        })
            if n_hmm % 2500 < CHUNK:
                print(f"{n_hmm} HMMs scanned, {len(hits)} domain hits, "
                      f"{time.time()-t0:.0f}s elapsed", flush=True)
    domtbl.close()
    if not domtbl_ok:
        os.remove(domtbl_path)
    print(f"scan done: {n_hmm} HMMs, {len(hits)} domain hits, "
          f"{time.time()-t0:.0f}s", flush=True)
    return hits, n_hmm, pyhmmer.__version__, domtbl_ok


def choose_hits(hits):
    """Per enzyme, pick best ordered NTD/RD/ZD domain hits."""
    by_enz = defaultdict(lambda: defaultdict(list))
    for h in hits:
        if h["pfam_accession"] in FAMILIES:
            by_enz[h["enzyme_id"]][h["pfam_accession"]].append(h)
    chosen, dup_flags = {}, {}
    for eid, fam_hits in by_enz.items():
        cands = {}
        dup = []
        for acc in FAMILIES:
            lst = sorted(fam_hits.get(acc, []), key=lambda h: -h["score"])[:5]
            cands[acc] = lst
            if len(fam_hits.get(acc, [])) > 1:
                dup.append(acc)
        dup_flags[eid] = ";".join(dup)
        best, best_score = None, None
        pools = [cands[a] or [None] for a in ("PF00239", "PF07508", "PF13408")]
        for n in pools[0]:
            for r in pools[1]:
                for z in pools[2]:
                    seq = [h for h in (n, r, z) if h]
                    starts = [h["env_from"] for h in seq]
                    if starts != sorted(starts):
                        continue
                    score = sum(h["score"] for h in seq)
                    if best_score is None or score > best_score:
                        best, best_score = (n, r, z), score
        chosen[eid] = best if best else (None, None, None)
    return chosen, dup_flags


def cuts_from_hits(triple, length):
    n, r, z = triple
    cut1 = (n["env_to"] + r["env_from"]) // 2 if n and r else None
    cut2 = (r["env_to"] + z["env_from"]) // 2 if r and z else None
    return cut1, cut2


def build_segments(enzymes, chosen, cluster_of):
    lengths = {eid: len(s) for eid, s in enzymes.items()}
    full = {}
    for eid, triple in chosen.items():
        if all(triple):
            c1, c2 = cuts_from_hits(triple, lengths[eid])
            if c1 and c2 and 1 <= c1 < c2 < lengths[eid]:
                full[eid] = (c1, c2)
    p1 = statistics.median(c1 / lengths[e] for e, (c1, c2) in full.items())
    p2 = statistics.median(c2 / lengths[e] for e, (c1, c2) in full.items())
    print(f"fully annotated {len(full)}/{len(enzymes)}; "
          f"median cut proportions {p1:.3f}, {p2:.3f}", flush=True)
    cluster_members = defaultdict(list)
    for eid, cl in cluster_of.items():
        if eid in full:
            cluster_members[cl].append(eid)

    rows = {}
    for eid, L in lengths.items():
        triple = chosen.get(eid, (None, None, None))
        c1, c2 = cuts_from_hits(triple, L)
        src = ["pfam" if triple[0] else None,
               "pfam" if triple[1] else None,
               "pfam" if triple[2] else None]
        if c1 is None or c2 is None:
            donor = None
            cl = cluster_of.get(eid)
            if cl and cluster_members.get(cl):
                donor = min(cluster_members[cl],
                            key=lambda e: abs(lengths[e] - L))
            if donor is not None:
                d1, d2 = full[donor]
                if c1 is None:
                    c1 = round(d1 / lengths[donor] * L)
                if c2 is None:
                    c2 = round(d2 / lengths[donor] * L)
                src = [s or "cluster_transfer" for s in src]
            else:
                if c1 is None:
                    c1 = min(130, max(1, round(p1 * L)))
                if c2 is None:
                    c2 = round(p2 * L)
                src = [s or "fixed_proportion" for s in src]
        c1 = max(1, min(c1, L - 2))
        c2 = max(c1 + 1, min(c2, L - 1))
        rows[eid] = {
            "enzyme_id": eid, "protein_length": L,
            "seg1_start": 1, "seg1_end": c1,
            "seg2_start": c1 + 1, "seg2_end": c2,
            "seg3_start": c2 + 1, "seg3_end": L,
            "seg1_source": src[0], "seg2_source": src[1], "seg3_source": src[2],
            "triple": triple,
        }
    return rows, full, (p1, p2)


def qc(enzymes, names, hits, chosen, rows, full):
    n = len(enzymes)
    cov = {}
    for acc in FAMILIES:
        cov[acc] = sum(1 for t in chosen.values()
                       if t[list(FAMILIES).index(acc)])
    fam_enzymes = defaultdict(set)
    for h in hits:
        fam_enzymes[h["pfam_accession"]].add(h["enzyme_id"])
    fam_names = {}
    for h in hits:
        fam_names[h["pfam_accession"]] = h["pfam_name"]
    top_other = sorted(
        ((acc, fam_names[acc], len(es)) for acc, es in fam_enzymes.items()
         if acc not in FAMILIES),
        key=lambda x: -x[2])[:30]
    seg_lens = {f"seg{i}": [r[f"seg{i}_end"] - r[f"seg{i}_start"] + 1
                            for r in rows.values()] for i in (1, 2, 3)}
    def dist(vals):
        vals = sorted(vals)
        return {"min": vals[0], "p25": vals[len(vals)//4],
                "median": statistics.median(vals),
                "p75": vals[3*len(vals)//4], "max": vals[-1]}
    named = {}
    for eid, ns in names.items():
        for nm in ns:
            if nm.lower() in ("bxb1", "phic31", "tp901-1", "tp901"):
                r = rows[eid]
                named[nm] = {"enzyme_id": eid, "length": r["protein_length"],
                             "segs": [[r[f"seg{i}_start"], r[f"seg{i}_end"]]
                                      for i in (1, 2, 3)],
                             "sources": [r[f"seg{i}_source"] for i in (1, 2, 3)]}
    outliers = {"lt400": 0, "lt400_full": 0, "gt700": 0, "gt700_full": 0}
    for eid, seq in enzymes.items():
        if len(seq) < 400:
            outliers["lt400"] += 1
            outliers["lt400_full"] += eid in full
        if len(seq) > 700:
            outliers["gt700"] += 1
            outliers["gt700_full"] += eid in full
    src_counts = Counter(r[f"seg{i}_source"] for r in rows.values()
                         for i in (1, 2, 3))
    return {
        "n_enzymes": n,
        "coverage": {acc: {"count": cov[acc], "frac": cov[acc] / n}
                     for acc in FAMILIES},
        "all_three": {"count": len(full), "frac": len(full) / n},
        "segment_source_counts": dict(src_counts),
        "segment_lengths": {k: dist(v) for k, v in seg_lens.items()},
        "top_other_families": [
            {"accession": a, "name": nm, "enzymes": c}
            for a, nm, c in top_other],
        "named_enzymes": named,
        "length_outliers": outliers,
        "total_domain_hits": len(hits),
        "enzymes_with_any_hit": len({h["enzyme_id"] for h in hits}),
    }


def main():
    os.makedirs(WORK, exist_ok=True)
    final_table = find_file("final_table.tsv*")
    enzymes, names = load_enzymes(final_table)
    print(f"{len(enzymes)} unique enzymes from {final_table}", flush=True)
    try:
        cluster_of = load_clusters(find_file("enzyme_clusters_0.5.tsv*"))
        print(f"cluster mapping for {len(cluster_of)} enzymes", flush=True)
    except FileNotFoundError:
        cluster_of = {}
        print("no cluster file mounted; cluster transfer disabled", flush=True)

    release = pfam_release()
    print(f"Pfam release line: {release}", flush=True)
    hmm_path = download(PFAM_URL, os.path.join(WORK, "Pfam-A.hmm.gz"))
    sha = hashlib.sha256()
    with open(hmm_path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    print(f"Pfam-A.hmm.gz sha256 {sha.hexdigest()}", flush=True)

    domtbl_path = os.path.join(WORK, "pfam_domtblout.txt.gz")
    hits, n_hmm, pyhmmer_version, domtbl_ok = scan(enzymes, hmm_path, domtbl_path)

    with gzip.open(os.path.join(WORK, "pfam_hits.tsv.gz"), "wt", newline="") as f:
        w = csv.DictWriter(f, delimiter="\t", fieldnames=[
            "enzyme_id", "pfam_accession", "pfam_name", "ali_from", "ali_to",
            "env_from", "env_to", "evalue", "score"])
        w.writeheader()
        for h in sorted(hits, key=lambda h: (h["enzyme_id"], h["env_from"])):
            w.writerow(h)

    chosen, dup_flags = choose_hits(hits)
    rows, full, props = build_segments(enzymes, chosen, cluster_of)

    with open(os.path.join(WORK, "enzyme_domains.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["enzyme_id", "protein_length",
                    "seg1_start", "seg1_end", "seg2_start", "seg2_end",
                    "seg3_start", "seg3_end",
                    "seg1_source", "seg2_source", "seg3_source",
                    "pf00239_evalue", "pf00239_score",
                    "pf07508_evalue", "pf07508_score",
                    "pf13408_evalue", "pf13408_score",
                    "duplicate_family_hits"])
        for eid in sorted(rows):
            r = rows[eid]
            t = r["triple"]
            w.writerow([eid, r["protein_length"],
                        r["seg1_start"], r["seg1_end"],
                        r["seg2_start"], r["seg2_end"],
                        r["seg3_start"], r["seg3_end"],
                        r["seg1_source"], r["seg2_source"], r["seg3_source"],
                        t[0]["evalue"] if t[0] else "",
                        t[0]["score"] if t[0] else "",
                        t[1]["evalue"] if t[1] else "",
                        t[1]["score"] if t[1] else "",
                        t[2]["evalue"] if t[2] else "",
                        t[2]["score"] if t[2] else "",
                        dup_flags.get(eid, "")])

    summary = qc(enzymes, names, hits, chosen, rows, full)
    summary.update({
        "pfam_release_line": release,
        "pfam_hmm_sha256": sha.hexdigest(),
        "pyhmmer_version": pyhmmer_version,
        "n_hmms_scanned": n_hmm,
        "median_cut_proportions": props,
        "domtblout_saved": domtbl_ok,
    })
    with open(os.path.join(WORK, "qc_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    cov = summary["coverage"]
    readme = f"""# Recombinase Pfam domain annotation

Full Pfam-A scan of all {summary['n_enzymes']} unique recombinase enzymes
from the private `recombinase` dataset final table, for 3-segment
(NTD/RD/ZD) domain pooling.

## Method
- Pfam release: {release}
- Pfam-A.hmm.gz sha256: {sha.hexdigest()}
- Scanner: pyhmmer {pyhmmer_version} (HMMER3 bindings), hmmsearch against
  the complete Pfam-A library ({n_hmm} HMMs), gathering thresholds
  (bit_cutoffs="gathering"), CPU only.
- Segments: NTD=PF00239, RD=PF07508, ZD=PF13408. Cut points at midpoints
  between adjacent domain envelope coordinates; terminal regions assigned
  to seg1/seg3; segments partition the full length (1-based closed).
- Missing-domain fallback: boundary transfer scaled by length from the
  nearest fully annotated enzyme in the same MMseqs2 50% protein cluster,
  else fixed proportions (NTD ~130aa, remainder by median cut proportions
  {props[0]:.3f}/{props[1]:.3f}). Per-segment source recorded in the table.

## Files
- enzyme_domains.tsv: per-enzyme segment boundaries, sources, family
  evalues/scores, duplicate-hit flags.
- pfam_hits.tsv.gz: all domain hits above gathering thresholds.
- pfam_domtblout.txt.gz: raw HMMER domain table output (if saved).
- qc_summary.json: full QC numbers.

## QC
- PF00239 coverage: {cov['PF00239']['count']} ({cov['PF00239']['frac']:.1%})
- PF07508 coverage: {cov['PF07508']['count']} ({cov['PF07508']['frac']:.1%})
- PF13408 coverage: {cov['PF13408']['count']} ({cov['PF13408']['frac']:.1%})
- All three: {summary['all_three']['count']} ({summary['all_three']['frac']:.1%})
- Segment source counts (3 per enzyme): {summary['segment_source_counts']}
- Total domain hits: {summary['total_domain_hits']}
"""
    with open(os.path.join(WORK, "README.md"), "w") as f:
        f.write(readme)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
