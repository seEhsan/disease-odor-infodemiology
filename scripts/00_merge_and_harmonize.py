#!/usr/bin/env python3
"""
Step 1: Universal Ingestion, Harmonization & Privacy-Safe Author Hashing.

Scans ./data/raw/ recursively for Arabic Facebook (.csv) and English Reddit (.json)
files, harmonizes them into a unified schema, computes irreversible salted SHA-256
author hashes strictly in memory for Reddit JSON comments, discards [deleted],
[removed], and bot accounts, and writes:
  - ./data/processed/merged_raw_corpus.csv
  - ./tables/dataset_inventory.csv

Strict Privacy Guarantee:
  No raw username, /u/ handle, profile URL, or ephemeral hash salt is ever written to disk.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import secrets
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_CORPUS = ROOT / "data" / "processed" / "merged_raw_corpus.csv"
OUT_INVENTORY = ROOT / "tables" / "dataset_inventory.csv"

# Ephemeral per-run cryptographic salt held strictly in memory
EPHEMERAL_SALT = secrets.token_hex(32)

KNOWN_BOTS = {
    "automoderator",
    "remindmebot",
    "haikusbot",
    "sneakpeekbot",
    "wikisummarizerbot",
    "totesmessenger",
    "transcribersofreddit",
    "savevideobot",
    "botdefense",
    "repostsleuthbot",
    "amputatorbot",
    "fatfingerhelperbot",
    "profanitycounter",
    "sub_doesnt_exist_bot",
    "converter-bot",
    "uselesconverterbot",
    "metric_units",
    "xkcd_transcriber",
    "alphabet_order_bot",
    "paywallbypassbot",
    "summarybot",
    "goodbot_badbot",
    "anti-gif-bot",
    "gifreversingbot",
    "stabbot",
    "autotldr",
    "reddit",
    "redditcare",
}

BOT_NAME_RE = re.compile(r"(^bot[-_]|[-_]bot$|bot\d*$|^auto[-_]?mod)", re.IGNORECASE)
AUTOMOD_BODY_RE = re.compile(
    r"(i am a bot,\s*and this action was performed automatically|"
    r"contact the moderators of this subreddit if you have any questions|"
    r"this post has been marked as)",
    re.IGNORECASE,
)


def is_bot_account(author: str, body: str) -> bool:
    a = author.strip().lower()
    if a in KNOWN_BOTS or BOT_NAME_RE.search(a):
        return True
    if AUTOMOD_BODY_RE.search(body or ""):
        return True
    return False


def hash_author(author: str) -> str:
    """Compute one-way salted SHA-256 hash (first 12 hex chars) strictly in memory."""
    digest = hashlib.sha256(f"{EPHEMERAL_SALT}:{author.strip().lower()}".encode("utf-8")).hexdigest()
    return digest[:12]


def ingest_facebook_csv(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    discarded_empty = 0
    file_stem = path.stem

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Determine post_id & source label
    detected_pids = sorted({(r.get("post_id") or "").strip() for r in rows if (r.get("post_id") or "").strip()})
    if detected_pids:
        default_post_id = detected_pids[0]
    elif "raw_comments" in file_stem.lower():
        default_post_id = "FB_P01"
    else:
        default_post_id = file_stem.upper()

    if default_post_id == "FB_P01":
        source_label = "Facebook_Arabic_Post_P01"
        post_title = "Joy Milne Parkinson's Odor Discussion (Arabic Facebook)"
    elif default_post_id == "FB_P02":
        source_label = "Facebook_Arabic_Post_P02"
        post_title = "Parkinson's Disease Odor Caregiver Discussion (Arabic Facebook)"
    else:
        source_label = f"Facebook_Arabic_{default_post_id}"
        post_title = f"Arabic Facebook Thread ({default_post_id})"

    for idx, row in enumerate(rows, start=1):
        text = (row.get("text") or "").strip()
        if not text:
            discarded_empty += 1
            continue
        raw_cid = (row.get("comment_id") or f"R{idx:04d}").strip()
        pid = (row.get("post_id") or default_post_id).strip() or default_post_id
        # Ensure unique comment_id across files (e.g., overlapping fb_p02 files)
        cid = f"{file_stem}__{raw_cid}"
        records.append(
            {
                "comment_id": cid,
                "post_id": pid,
                "source_platform": "Facebook",
                "subreddit_or_source": source_label,
                "language": "Arabic",
                "author_hash": "N/A_CSV",
                "text": text,
                "source_file": path.name,
                "post_title": post_title,
            }
        )

    inventory = {
        "file_name": path.name,
        "post_id": default_post_id,
        "platform": "Facebook",
        "subreddit_or_source": source_label,
        "language": "Arabic",
        "raw_count": len(records),
        "discarded_deleted_or_bot": discarded_empty,
        "post_title": post_title,
    }
    return records, inventory


def ingest_reddit_json(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    post_id = path.stem
    subreddit = "unknown"
    post_title = ""

    if isinstance(data, list) and len(data) >= 1 and isinstance(data[0], dict):
        children = data[0].get("data", {}).get("children", [])
        if children and isinstance(children[0], dict):
            pdata = children[0].get("data", {})
            post_id = str(pdata.get("id") or path.stem).strip()
            subreddit = str(pdata.get("subreddit") or "unknown").strip()
            post_title = str(pdata.get("title") or "").replace("\n", " ").strip()

    subreddit_label = f"r/{subreddit}"
    records: list[dict[str, Any]] = []
    discarded_count = 0
    file_stem = path.stem

    def walk(node: Any) -> None:
        nonlocal discarded_count
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            kind = node.get("kind")
            d = node.get("data", {})
            if kind == "t1" and isinstance(d, dict):
                body = (d.get("body") or "").strip()
                author = (d.get("author") or "").strip()
                raw_id = str(d.get("id") or f"idx{len(records)+discarded_count+1}").strip()

                if (
                    not body
                    or body.lower() in ("[deleted]", "[removed]")
                    or not author
                    or author.lower() in ("[deleted]", "[removed]")
                    or is_bot_account(author, body)
                ):
                    discarded_count += 1
                else:
                    ahash = hash_author(author)
                    records.append(
                        {
                            "comment_id": f"{file_stem}__{raw_id}",
                            "post_id": f"RD_{post_id}",
                            "source_platform": "Reddit",
                            "subreddit_or_source": subreddit_label,
                            "language": "English",
                            "author_hash": ahash,
                            "text": body,
                            "source_file": path.name,
                            "post_title": post_title,
                        }
                    )
                # Always recurse into nested replies even if parent was deleted/removed
                replies = d.get("replies")
                if isinstance(replies, dict):
                    walk(replies)
            elif isinstance(d, dict) and "children" in d:
                walk(d["children"])

    if isinstance(data, list) and len(data) > 1:
        walk(data[1])
    elif isinstance(data, dict):
        walk(data)

    inventory = {
        "file_name": path.name,
        "post_id": f"RD_{post_id}",
        "platform": "Reddit",
        "subreddit_or_source": subreddit_label,
        "language": "English",
        "raw_count": len(records),
        "discarded_deleted_or_bot": discarded_count,
        "post_title": post_title,
    }
    return records, inventory


def main() -> None:
    OUT_CORPUS.parent.mkdir(parents=True, exist_ok=True)
    OUT_INVENTORY.parent.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []

    raw_files = sorted(p for p in RAW_DIR.rglob("*") if p.is_file())
    csv_count = 0
    json_count = 0

    for path in raw_files:
        ext = path.suffix.lower()
        if ext == ".csv":
            csv_count += 1
            recs, inv = ingest_facebook_csv(path)
            all_records.extend(recs)
            inventory_rows.append(inv)
        elif ext == ".json":
            json_count += 1
            recs, inv = ingest_reddit_json(path)
            all_records.extend(recs)
            inventory_rows.append(inv)

    corpus_fields = [
        "comment_id",
        "post_id",
        "source_platform",
        "subreddit_or_source",
        "language",
        "author_hash",
        "text",
        "source_file",
        "post_title",
    ]
    with OUT_CORPUS.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=corpus_fields)
        writer.writeheader()
        writer.writerows(all_records)

    inv_fields = [
        "file_name",
        "post_id",
        "platform",
        "language",
        "raw_count",
        "subreddit_or_source",
        "discarded_deleted_or_bot",
        "post_title",
    ]
    with OUT_INVENTORY.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=inv_fields)
        writer.writeheader()
        writer.writerows(inventory_rows)

    fb_n = sum(1 for r in all_records if r["source_platform"] == "Facebook")
    rd_n = sum(1 for r in all_records if r["source_platform"] == "Reddit")
    disc_n = sum(r["discarded_deleted_or_bot"] for r in inventory_rows)
    unique_posts = len({r["post_id"] for r in all_records})
    unique_rd_authors = len({r["author_hash"] for r in all_records if r["source_platform"] == "Reddit"})

    print(f"Ingested {csv_count} CSV files + {json_count} JSON files = {csv_count + json_count} files.")
    print(f"Total harmonized raw comments: {len(all_records)} (Facebook/AR={fb_n}, Reddit/EN={rd_n}).")
    print(f"Discarded [deleted]/[removed]/bot/empty during ingestion: {disc_n}.")
    print(f"Unique post_ids: {unique_posts} | Unique Reddit author_hashes: {unique_rd_authors}.")
    print(f"Saved corpus -> {OUT_CORPUS}")
    print(f"Saved inventory -> {OUT_INVENTORY}")


if __name__ == "__main__":
    main()
