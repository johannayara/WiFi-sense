"""
[file]          resnet_runner.py
[description]   single-room ResNet1D task dispatcher. "count" uses ResNet1DCountRegressor and
                "localization" uses ResNet1DLocalizer; "location" (a-e multi-label) belongs to
                AMAR_WO_RVQ.
"""

from src.models.resnet1d import run_resnet1d_localization
from src.models.resnet_count import _run_count


def run_resnet1d(data_train_x,
                 data_train_y,
                 data_test_x,
                 data_test_y,
                 var_repeat=10, var_task="count", var_env="empty_room",
                 save_path="./visualizations/temp"):
    """
    [description]
    : normal single-room runner for ResNet1D. It follows the run_main dispatch convention
          run_model(data_train_x, data_train_y, data_test_x, data_test_y,
                    var_repeat, var_task, var_env, save_path)
      "count" trains ResNet1DCountRegressor; "localization" trains ResNet1DLocalizer on continuous
      (x, y) targets. ResNet1D is not a multi-label classifier, so "location"/"activity" are
      rejected.
    : var_task: "count" or "localization"
    : return: dict, averaged metrics with SE
    """
    if var_task == "count":
        return _run_count(data_train_x, data_train_y, data_test_x, data_test_y, var_repeat,
                          var_env)
    if var_task == "localization":
        return run_resnet1d_localization(data_train_x, data_train_y, data_test_x, data_test_y,
                                         var_repeat, var_env, save_path)
    raise ValueError(f"run_resnet1d supports 'count' or 'localization', got {var_task!r}; "
                     f"'location' (a-e multi-label) belongs to AMAR_WO_RVQ")
