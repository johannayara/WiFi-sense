

source .venv/bin/activate

export COMBOS="visualizations/cross_domain/empty_room_classroom/<N>/model.pth|meeting_room|empty_room,classroom" 
export GATES="off,calibrated,peakThr,q05,q10,q25,q50,q75,q90" 
export MAX_JOBS=1 
scripts/test_scripts/sweep_gate_checkpoint.sh > "./output/sweep_gate_test.txt" 2>&1
