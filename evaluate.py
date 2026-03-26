#!/usr/bin/env python3
"""
evaluate.py — System Performance Evaluation
Measures:
  - MRR    (Mean Reciprocal Rank) — where does the first correct result appear?
  - Hit@1  — is the correct document ranked #1?
  - Hit@K  — is the correct document anywhere in top-K?
  - P@K    — fraction of top-K results that are relevant (1 relevant per query)

Run:
    python evaluate.py
    python evaluate.py --top_k 3
"""

import sys, os, json, logging, argparse
sys.path.insert(0, os.path.dirname(__file__))

from src.search_engine import SearchEngine
logging.basicConfig(level=logging.WARNING)

EVAL_QUERIES = [
    {
        "query": "time frequency attention mechanism for acoustic echo cancellation",
        "relevant": ["Application_of_Multi-Scale_Convolutional_Time-Frequency_Attention_Mechanism_in_Complex_Acoustic_Echo_Cancellation.pdf"]
    },
    {
        "query": "adaptive beamforming antenna arrays",
        "relevant": ["Antenna Theory Analysis and Design 3rd ed.pdf"]
    },
    {
        "query": "LoRa based positioning using machine learning",
        "relevant": ["Analysis of time-weighted LoRa-basedpositioningusingmachinelearning.pdf"]
    },
    {
        "query": "IoT medicine reminder dispenser for elderly patients",
        "relevant": ["IoT-_Based_Real-_Time_Medicine_Reminder_and_Dispenser_for_Elderly_Patients.pdf"]
    },
    {
        "query": "prescription reading smart medicine dispenser OCR",
        "relevant": ["IoT_Enabled_Prescription_Reading_Smart_Medicine_Dispenser_Implementing_Maximally_Stable_Extremal_Regions_and_OCR.pdf"]
    },
    {
        "query": "millimeter wave Vivaldi MIMO antenna for wearable applications",
        "relevant": ["Design_and_Analysis_of_a_Low_Profile_Millimeter-Wave_Band_Vivaldi_MIMO_Antenna_for_Wearable_WBAN_Applications.pdf"]
    },
    {
        "query": "pattern reconfigurable antipodal Vivaldi SIW filtenna",
        "relevant": ["A_Pattern_Reconfigurable_Antipodal_Vivaldi_SIW_Filtenna_at_K_band.pdf"]
    },
    {
        "query": "developmental dyslexia detection using convolutional transformer networks",
        "relevant": ["Eye-tracking_based_Detection_of_Developmental_Dyslexia_in_Children_Using_Convolutional-Transformer_Network.pdf"]
    }
]

BAR = "=" * 65
SEP = "-" * 65

def evaluate_all(engine, queries, top_k):
    rr_scores, hit1_scores, hitk_scores = [], [], []
    per_query = []

    for item in queries:
        query    = item['query']
        relevant = set(item['relevant'])
        results  = engine.search(query, top_k=top_k)
        files    = [r['filename'] for r in results]
        scores   = [r['score'] for r in results]

        # MRR — reciprocal rank of first relevant hit
        rr = 0.0
        for rank, f in enumerate(files, 1):
            if f in relevant:
                rr = 1.0 / rank
                break

        hit1 = 1 if (files and files[0] in relevant) else 0
        hitk = 1 if any(f in relevant for f in files) else 0

        rr_scores.append(rr)
        hit1_scores.append(hit1)
        hitk_scores.append(hitk)

        per_query.append({
            'query':     query,
            'relevant':  list(relevant),
            'retrieved': files,
            'scores':    [round(s, 4) for s in scores],
            'rr':        round(rr, 3),
            'hit@1':     hit1,
            f'hit@{top_k}': hitk,
        })

    import numpy as np
    return {
        'mrr':       round(float(np.mean(rr_scores)), 3),
        'hit_at_1':  round(float(np.mean(hit1_scores)), 3),
        f'hit_at_{top_k}': round(float(np.mean(hitk_scores)), 3),
        'top_k':     top_k,
        'num_queries': len(queries),
        'per_query': per_query,
    }

def print_results(m, top_k):
    print(f"\n{BAR}")
    print("  RETRIEVAL EVALUATION RESULTS")
    print(BAR)
    print(f"  Queries evaluated : {m['num_queries']}")
    print(f"  Top-K             : {top_k}")
    print(f"\n  {'Metric':<30} {'Score':>8}  {'Interpretation'}")
    print(f"  {SEP}")

    def grade(v, t1, t2):
        return "Excellent" if v >= t1 else ("Good" if v >= t2 else "Fair")

    rows = [
        ("MRR (Mean Reciprocal Rank)", m['mrr'],       0.90, 0.70,
         "How high does #1 relevant result rank?"),
        ("Hit@1  (Correct at rank 1)", m['hit_at_1'],  0.80, 0.60,
         "% queries where top result is correct"),
        (f"Hit@{top_k} (Correct in top {top_k})", m[f'hit_at_{top_k}'],
         0.95, 0.80, f"% queries with a hit in top {top_k}"),
    ]
    for name, val, t1, t2, interp in rows:
        g = grade(val, t1, t2)
        print(f"  {name:<30} {val:>8.3f}  → {g}")

    print(f"\n{BAR}")
    print("  PER-QUERY BREAKDOWN")
    print(BAR)

    for i, q in enumerate(m['per_query'], 1):
        icon = "✅" if q['hit@1'] else ("🔶" if q[f'hit@{top_k}'] else "❌")
        print(f"\n  [{i}] {icon}  {q['query'][:56]}")
        print(f"       Expected : {q['relevant']}")
        print(f"       Retrieved: {q['retrieved']}")
        print(f"       Scores   : {q['scores']}")
        print(f"       RR={q['rr']:.2f}  Hit@1={q['hit@1']}  Hit@{top_k}={q[f'hit@{top_k}']}")

    # Summary grade
    mrr = m['mrr']
    h1  = m['hit_at_1']
    print(f"\n{BAR}")
    if mrr >= 0.9 and h1 >= 0.8:
        overall = "Excellent 🏆  (Strong retrieval quality on this evaluation set)"
    elif mrr >= 0.7 and h1 >= 0.6:
        overall = "Good ✅  (Strong semantic matching)"
    elif mrr >= 0.5:
        overall = "Acceptable ⚠️  (Consider larger model or more data)"
    else:
        overall = "Needs work ❌  (Review selectors or expand corpus)"
    print(f"  Overall: {overall}")
    print(f"{BAR}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--store_dir', default='outputs/store_real')
    parser.add_argument('--model',     default='all-MiniLM-L6-v2')
    parser.add_argument('--top_k',     type=int, default=5)
    args = parser.parse_args()

    print(f"\nLoading index from {args.store_dir}...")
    engine = SearchEngine(model_name=args.model)
    engine.load_index(args.store_dir)

    print(f"Running evaluation on {len(EVAL_QUERIES)} queries (top_k={args.top_k})...")
    metrics = evaluate_all(engine, EVAL_QUERIES, args.top_k)
    print_results(metrics, args.top_k)

    os.makedirs('outputs', exist_ok=True)
    out = 'outputs/evaluation_results_real.json'
    with open(out, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Results saved → {out}\n")

if __name__ == '__main__':
    main()
