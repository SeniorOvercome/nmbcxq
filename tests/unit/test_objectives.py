# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import torch


def test_approx_ndcg_objective_returns_finite_gradient_for_two_daily_groups():
    from tensoralpha.training import ApproxNDCGObjective

    scores = torch.tensor([0.1, 0.5, 0.9, 0.8, 0.4, 0.2], requires_grad=True)
    targets = torch.tensor([0.1, 0.5, 0.9, 0.9, 0.5, 0.1])
    loss = ApproxNDCGObjective(temperature=0.2)(scores, targets, group_sizes=[3, 3])

    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(scores.grad).all()


def test_rank_ic_objective_prefers_aligned_daily_ordering():
    from tensoralpha.training import RankICObjective

    target = torch.tensor([0.0, 0.5, 1.0])
    aligned = RankICObjective()(torch.tensor([0.1, 0.5, 0.9]), target, group_sizes=[3])
    reversed_loss = RankICObjective()(torch.tensor([0.9, 0.5, 0.1]), target, group_sizes=[3])

    assert aligned < reversed_loss


def test_top_n_asymmetric_objective_penalizes_high_target_errors_more():
    from tensoralpha.training import TopNAsymmetricObjective

    objective = TopNAsymmetricObjective(top_fraction=0.5, high_weight=3.0)
    targets = torch.tensor([0.0, 1.0])
    low_error = objective(torch.tensor([1.0, 1.0]), targets, group_sizes=[2])
    high_error = objective(torch.tensor([0.0, 0.0]), targets, group_sizes=[2])

    assert high_error > low_error


def test_mse_objective_uses_provided_liquidity_weights():
    from tensoralpha.training import MSEObjective

    loss = MSEObjective()(
        torch.tensor([0.0, 2.0]),
        torch.tensor([1.0, 0.0]),
        sample_weights=torch.tensor([1.0, 3.0]),
    )

    assert torch.isclose(loss, torch.tensor(3.25))
