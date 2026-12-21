# Cluster pull archive — 2026-12-21

All artifacts previously under `output/` and `visualizations/` were moved here.

## Layout

```text
pulled_runs/2026-12-21/
├── output/
│   ├── count_diagnostics/
│   ├── cross_domain/
│   ├── density_checkpoints/
│   ├── diagnose/
│   ├── few_shot_multi_rooms/
│   ├── hyperparameter_search/
│   ├── localizer_diagnostics/
│   ├── logs/
│   ├── matrix/
│   ├── phase_vs_amp/
│   ├── questions/
│   ├── sim_wimans/
│   ├── smoke/
│   └── diagnose_loc.txt
└── visualizations/
    ├── cross_domain/
    ├── density_map/
    ├── few_shot_hwild_to_wimans/
    └── few_shot_wimans_to_wimans/
```

This mirrors the original top-level `output/` and `visualizations/` organisation.

## Notes

- Repo-level `output/` and `visualizations/` are now empty and will be recreated by future runs.
- JSON references (`result_path`, `path.save_dir`, `final_result_path`) were rewritten from the old
  `output/...` paths to `pulled_runs/2026-12-21/output/...` (1,389 values across 624 files).
