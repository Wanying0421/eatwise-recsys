
import torch

from src.model.model import EatWiseModel


def make_model():
    return EatWiseModel(
        num_users=5,
        num_recipes=20,
        embedding_dim=8,
    )


def make_batch():
    return {
        "users": torch.tensor([0, 1, 2, 3]),
        "shown": torch.tensor([
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
        ]),
        "chosen_pos": torch.tensor([1, -1, 0, 2]),
        "ratings": torch.tensor([4.0, 0.0, 5.0, 3.0]),
        "nutrition_scores": torch.rand(4, 3),
        "outside_enrichment": 0.2,
    }


def test_compute_loss_returns_two_finite_losses():
    model = make_model()
    loss_rating, loss_click = model.compute_loss(make_batch())

    assert loss_rating.ndim == 0
    assert loss_click.ndim == 0
    assert torch.isfinite(loss_rating)
    assert torch.isfinite(loss_click)


def test_compute_loss_supports_backpropagation():
    model = make_model()
    loss_rating, loss_click = model.compute_loss(make_batch())

    (loss_rating + loss_click).backward()

    assert model.mu.grad is not None
    assert model.sigma_raw.grad is not None


def test_lambda_constraints_and_positive_sigma():
    model = make_model()
    users = torch.tensor([0, 1, 2, 3])

    lambda_f, lambda_c = model.get_user_weights(users)

    assert torch.all(lambda_c > 0)
    assert torch.all(lambda_c < lambda_f)
    assert torch.all(lambda_f < 1)
    assert model.sigma.item() > 0


def test_no_temptation_uses_enrichment_as_choice_score():
    model = make_model()
    batch = make_batch()

    users = batch["users"].unsqueeze(1).expand_as(batch["shown"])

    output = model(
        users,
        batch["shown"],
        batch["nutrition_scores"],
        0.2,
        no_temptation=True,
    )

    assert torch.allclose(
        output["choice_score"],
        output["enrichment"],
    )


def test_ignore_outside_option_uses_recipe_enrichment():
    model = make_model()
    batch = make_batch()

    users = batch["users"].unsqueeze(1).expand_as(batch["shown"])

    output = model(
        users,
        batch["shown"],
        batch["nutrition_scores"],
        0.2,
        ignore_outside_option=True,
    )

    assert torch.allclose(
        output["expected_enrichment"],
        output["enrichment"],
    )
