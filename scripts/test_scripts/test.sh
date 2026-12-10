

source .venv/bin/activate

for R in classroom meeting_room empty_room; do for B in resnet1d that; do
  python scripts/test_scripts/diagnose_localizer_fit.py --room $R --backbone $B --steps 2000
done; done

> "./output/diagnose_loc.txt" 2>&1