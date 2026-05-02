#!/usr/bin/env python3
"""
AskFirst — CLI Pattern Detection Runner
Usage:
    python run_patterns.py               # detect all users
    python run_patterns.py --user USR001 # single user
    python run_patterns.py --output results.json
"""

import argparse
import json
import sys
import os

# Allow running from repo root
sys.path.insert(0, os.path.dirname(__file__))

from reasoning_engine import (
    load_dataset,
    get_user,
    format_user_history,
    build_full_context,
    detect_patterns_stream,
    detect_all_patterns_stream,
    extract_json,
)


def run_single_user(user_id: str, dataset: dict) -> dict | None:
    user = get_user(dataset, user_id)
    if not user:
        print(f"[ERROR] User {user_id} not found.")
        return None

    print(f"\n{'='*60}")
    print(f"Analysing {user['name']} ({user_id}) — {len(user['conversations'])} sessions")
    print(f"{'='*60}")

    history = format_user_history(user)
    raw = ""
    print("\n[Streaming LLM output…]\n")
    for chunk in detect_patterns_stream(history):
        print(chunk, end="", flush=True)
        raw += chunk

    print("\n\n[Parsing JSON…]\n")
    result = extract_json(raw)
    if result is None:
        print("[ERROR] Could not parse JSON from LLM response.")
        print("Raw output saved to debug_output.txt")
        with open("debug_output.txt", "w") as f:
            f.write(raw)
        return None

    analysis = result if isinstance(result, dict) else result[0]
    return analysis


def run_all_users(dataset: dict) -> list | None:
    print(f"\n{'='*60}")
    print("Analysing ALL USERS — cross-conversation pattern detection")
    print(f"{'='*60}")

    context = build_full_context(dataset)
    raw = ""
    print("\n[Streaming LLM output…]\n")
    for chunk in detect_all_patterns_stream(context):
        print(chunk, end="", flush=True)
        raw += chunk

    print("\n\n[Parsing JSON…]\n")
    result = extract_json(raw)
    if result is None:
        print("[ERROR] Could not parse JSON.")
        with open("debug_output.txt", "w") as f:
            f.write(raw)
        return None

    return result if isinstance(result, list) else [result]


def pretty_print_analysis(analysis: dict):
    print(f"\n{'─'*60}")
    print(f"USER: {analysis.get('user_id')} | {len(analysis.get('patterns', []))} patterns found")
    print(f"{'─'*60}")

    if analysis.get("reasoning_trace"):
        print(f"\n🧠 REASONING TRACE:\n{analysis['reasoning_trace']}")

    for i, p in enumerate(analysis.get("patterns", []), 1):
        print(f"\n  Pattern #{i}: {p.get('title')}")
        print(f"  Sessions  : {', '.join(p.get('sessions_involved', []))}")
        print(f"  Temporal  : {p.get('temporal_gap_weeks')} weeks gap")
        print(f"  Cause     : {p.get('cause')}")
        print(f"  Effect    : {p.get('effect')}")
        print(f"  Confidence: {p.get('confidence')} — {p.get('confidence_justification')}")
        print(f"  Logic     : {p.get('temporal_logic')}")
        contra = p.get("contradicting_evidence", "none found")
        print(f"  Contra    : {contra}")


def main():
    parser = argparse.ArgumentParser(description="AskFirst Pattern Detection CLI")
    parser.add_argument("--user", type=str, default=None, help="User ID (e.g. USR001). Default: all users.")
    parser.add_argument("--output", type=str, default=None, help="Save JSON output to file.")
    parser.add_argument("--data", type=str, default="data.json", help="Path to dataset JSON.")
    args = parser.parse_args()

    print("Loading dataset…")
    dataset = load_dataset(args.data)

    if args.user:
        result = run_single_user(args.user, dataset)
        if result:
            pretty_print_analysis(result)
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(result, f, indent=2)
                print(f"\n✅ Saved to {args.output}")
    else:
        results = run_all_users(dataset)
        if results:
            for r in results:
                pretty_print_analysis(r)
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(results, f, indent=2)
                print(f"\n✅ Saved to {args.output}")


if __name__ == "__main__":
    main()
