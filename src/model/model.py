
import torch
import torch.nn as nn
import torch.nn.functional as F


class EatWiseModel(nn.Module):
    """
    EatWise: temptation-aware healthy-eating recommender.

    Computes enrichment, temptation, choice probability,
    predicted rating and expected consumed enrichment.
    """

    def __init__(self, num_users, num_recipes, embedding_dim=32):
        super().__init__()

        if embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2.")

        self.num_users = num_users
        self.num_recipes = num_recipes
        self.embedding_dim = embedding_dim

        # User enrichment and temptation embeddings
        self.user_enrichment = nn.Embedding(num_users, embedding_dim)
        self.user_temptation = nn.Embedding(num_users, embedding_dim - 1)

        # Recipe embeddings
        self.recipe_enrichment = nn.Embedding(num_recipes, embedding_dim)
        self.recipe_temptation = nn.Embedding(num_recipes, embedding_dim)

        # User-specific raw parameters
        self.lambda_f_raw = nn.Embedding(num_users, 1)
        self.lambda_c_raw = nn.Embedding(num_users, 1)

        # Shared outside-option parameters
        self.mu = nn.Parameter(torch.tensor(0.0))
        self.sigma_raw = nn.Parameter(torch.tensor(0.5))

        # Small initialization
        nn.init.normal_(self.user_enrichment.weight, std=0.01)
        nn.init.normal_(self.user_temptation.weight, std=0.01)
        nn.init.normal_(self.recipe_enrichment.weight, std=0.01)
        nn.init.normal_(self.recipe_temptation.weight, std=0.01)

    @property
    def sigma(self):
        """Positive standard deviation of the outside-option noise."""
        return F.softplus(self.sigma_raw) + 1e-6

    def get_user_weights(self, user_ids):
        """
        Enforce 0 < lambda_C < lambda_F < 1.
        """
        lambda_f = torch.sigmoid(self.lambda_f_raw(user_ids))
        lambda_c = lambda_f * torch.sigmoid(self.lambda_c_raw(user_ids))
        return lambda_f, lambda_c

    def forward(
        self,
        user_ids,
        recipe_ids,
        nutrition_scores,
        outside_enrichment,
        no_temptation=False,
        ignore_outside_option=False,
    ):
        """
        Args:
            user_ids: User indices.
            recipe_ids: Recipe indices.
            nutrition_scores: Nutrition-based enrichment scores.
            outside_enrichment: Expected enrichment of the outside option.
            no_temptation: If True, choice depends only on enrichment.
            ignore_outside_option: If True, assume the recipe is consumed.

        Returns:
            Dictionary with enrichment, temptation, choice_score,
            predicted_rating, p_choose and expected_enrichment.
        """

        # User embeddings
        a = self.user_enrichment(user_ids)
        b_learned = self.user_temptation(user_ids)

        # First component of b is fixed to 1
        b_first = torch.ones_like(b_learned[..., :1])
        b = torch.cat([b_first, b_learned], dim=-1)

        # Recipe embeddings
        x = self.recipe_enrichment(recipe_ids)
        y = self.recipe_temptation(recipe_ids)

        # Enrichment and temptation
        enrichment = nutrition_scores + torch.sum(a * x, dim=-1)
        temptation = torch.sum(b * y, dim=-1)

        # Learned user weights
        lambda_f, lambda_c = self.get_user_weights(user_ids)
        lambda_f = lambda_f.squeeze(-1)
        lambda_c = lambda_c.squeeze(-1)

        # Choice score
        if no_temptation:
            choice_score = enrichment
        else:
            choice_score = (
                lambda_c * enrichment
                + (1.0 - lambda_c) * temptation
            )

        # Rating prediction keeps the learned lambda_F
        rating_score = (
            lambda_f * enrichment
            + (1.0 - lambda_f) * temptation
        )
        predicted_rating = 1.0 + 4.0 * torch.sigmoid(rating_score)

        # Probability of choosing the recipe
        z = (choice_score - self.mu) / self.sigma
        p_choose = torch.special.ndtr(z)

        # Expected consumed enrichment
        if ignore_outside_option:
            expected_enrichment = enrichment
        else:
            expected_enrichment = (
                p_choose * enrichment
                + (1.0 - p_choose) * outside_enrichment
            )

        return {
            "enrichment": enrichment,
            "temptation": temptation,
            "choice_score": choice_score,
            "predicted_rating": predicted_rating,
            "p_choose": p_choose,
            "expected_enrichment": expected_enrichment,
        }

    def compute_loss(self, batch):
        """
        Compute rating and click losses for a batch of rounds.

        Required batch keys:
            users
            shown
            chosen_pos
            ratings
            nutrition_scores
            outside_enrichment (optional, defaults to zero)

        Returns:
            (loss_rating, loss_click)
        """

        required = {
            "users",
            "shown",
            "chosen_pos",
            "ratings",
            "nutrition_scores",
        }
        missing = required.difference(batch.keys())
        if missing:
            raise KeyError(f"Missing batch fields: {sorted(missing)}")

        users = batch["users"]
        shown = batch["shown"]
        chosen_pos = batch["chosen_pos"]
        ratings = batch["ratings"]
        nutrition_scores = batch["nutrition_scores"]

        if shown.ndim != 2:
            raise ValueError("shown must have shape (batch_size, num_shown).")

        batch_size, num_shown = shown.shape

        if num_shown < 2:
            raise ValueError("Each round must show at least two recipes.")

        if nutrition_scores.shape != shown.shape:
            raise ValueError("nutrition_scores must have the same shape as shown.")

        # Expand user indices to match the shown recipes
        expanded_users = users.unsqueeze(1).expand(batch_size, num_shown)

        outside = batch.get("outside_enrichment", 0.0)
        if not torch.is_tensor(outside):
            outside = torch.full_like(nutrition_scores, float(outside))
        elif outside.ndim == 1:
            outside = outside.unsqueeze(1).expand_as(nutrition_scores)

        output = self(
            expanded_users,
            shown,
            nutrition_scores,
            outside,
        )

        choice_score = output["choice_score"]
        z = (choice_score - self.mu) / self.sigma

        # Position of the chosen recipe; -1 means outside option
        is_outside = chosen_pos < 0
        positions = (
            torch.arange(num_shown, device=shown.device).unsqueeze(0)
            == chosen_pos.unsqueeze(1)
        )

        # Outside rounds: all shown recipes lose to the outside option
        loss_outside = -torch.log(
            1.0 - torch.special.ndtr(z) + 1e-6
        ).mean(dim=1)

        # Recipe rounds: chosen recipe beats outside option and other recipes
        chosen_score = (choice_score * positions).sum(dim=1)
        chosen_z = (z * positions).sum(dim=1)

        beat_outside = -torch.log(
            torch.special.ndtr(chosen_z) + 1e-6
        )

        beat_others = (
            F.softplus(choice_score - chosen_score.unsqueeze(1))
            * (~positions)
        ).sum(dim=1) / (num_shown - 1)

        loss_click_per_round = torch.where(
            is_outside,
            loss_outside,
            beat_outside + beat_others,
        )
        loss_click = loss_click_per_round.mean()

        # Rating loss only applies to rounds with a chosen recipe
        in_platform = ~is_outside

        if in_platform.any():
            predicted_rating = (
                output["predicted_rating"] * positions
            ).sum(dim=1)

            loss_rating = (
                (predicted_rating[in_platform] - ratings[in_platform]) ** 2
            ).mean()
        else:
            # Differentiable zero when the whole batch chose outside
            loss_rating = choice_score.sum() * 0.0

        return loss_rating, loss_click
