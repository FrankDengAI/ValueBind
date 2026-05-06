import torch

from valuebind.metrics import mae, rmse, acc_within_relative, relative_error_percent, summarize_batch


def test_mae_rmse_perfect():
    x = torch.tensor([1.0, 2.0, 3.0])
    assert mae(x, x).item() == 0.0
    assert rmse(x, x).item() == 0.0


def test_acc_within_relative_all_in():
    pred = torch.tensor([100.0, 200.0])
    tgt = torch.tensor([105.0, 198.0])  # within 10%
    assert acc_within_relative(pred, tgt, threshold=0.10).item() == 1.0


def test_summarize_batch_keys():
    pred = torch.randn(8)
    tgt = torch.randn(8)
    d = summarize_batch(pred, tgt)
    assert "mae" in d and "rmse" in d and "rel_err_pct" in d
