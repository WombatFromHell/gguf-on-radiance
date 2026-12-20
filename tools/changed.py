#!/usr/bin/env python3
"""The tensors rad-convert must not take from the MTP head's donor (its --changed list). tools/pack.sh runs this.

  python3 tools/changed.py SOURCES.jsonl DONOR.list CHANGED.txt

`rad-convert --reuse` copies every weight whose name, shape and encoding match the donor's, not only the head's. The
donor is another model's container, and from tools/fetch_mtp_head.py it holds zeros outside the head. So everything
but the head's quantised weights is listed: the trunk, the vision tower, the n-gram tables, and the head's plain
weights, which the skeleton already holds with the norm gains corrected.

SOURCES.jsonl is `rad-convert --plan-only --sources`, DONOR.list `rad-info -v` of the donor. Prints how many weights
are left to copy from the donor."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I
import drafter  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sources, listing, out = sys.argv[1:]
    head = {name for name, (_, _, _, rule) in drafter.entries(listing).items() if rule != "checkpoint"}
    reused, wanted, changed = 0, set(), {}
    with open(sources) as f:
        for line in f:
            w = json.loads(line)
            reads = [p["tensor"] for p in w["pieces"] + w["scales"] if p]
            if w["name"] in head:
                reused += 1
                wanted.update(reads)
            else:
                changed.update(dict.fromkeys(reads))
    if reused != len(head):
        sys.exit(f"the plan has {reused} of the donor's {len(head)} quantised head weights")
    if wanted & changed.keys():
        sys.exit(f"read by the head and by other weights: {', '.join(sorted(wanted & changed.keys())[:5])}")
    with open(out, "w") as f:
        f.writelines(name + "\n" for name in changed)
    print(reused)


if __name__ == "__main__":
    main()
