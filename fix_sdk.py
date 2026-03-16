"""
fix_sdk.py
----------
One-time script that directly patches the Endee SDK bug in your virtualenv.

The bug:  endee/index.py line ~350 calls v_item.get("filter", None) on a
          Pydantic VectorItem object which doesn't support .get()

The fix:  Replace that line with a version that works on both dicts and objects.

Run once:
    python fix_sdk.py
"""

import os, sys, re

try:
    import endee
    sdk_dir = os.path.dirname(endee.__file__)
    index_path = os.path.join(sdk_dir, "index.py")
    print(f"Found SDK at: {index_path}")
except ImportError:
    print("ERROR: endee not installed. Run: pip install endee==0.1.20b1")
    sys.exit(1)

with open(index_path, "r", encoding="utf-8") as f:
    original = f.read()

# The broken line
BAD  = 'if v_item.get("filter", None):'
# The fixed line — works on both dicts and Pydantic models
GOOD = 'if (v_item.get("filter", None) if isinstance(v_item, dict) else getattr(v_item, "filter", None)):'

if BAD not in original:
    if GOOD in original:
        print("✅ SDK already patched — nothing to do.")
    else:
        print("⚠  Could not find the expected line. SDK version may differ.")
        print("   Search for 'v_item.get' in:", index_path)
    sys.exit(0)

patched = original.replace(BAD, GOOD, 1)

with open(index_path, "w", encoding="utf-8") as f:
    f.write(patched)

print("✅ SDK patched successfully!")
print(f"   Fixed line in: {index_path}")
print("\nYou can now run:  streamlit run app.py")
