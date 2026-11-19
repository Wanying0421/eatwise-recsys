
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

        self.num_users = num_users
        self.num_recipes = num_recipes
        self.embedding_dim = embedding_dim

        # User enrichment embeddings (a_j)
        self.user_enrichment = nn.Embedding(
            num_users, embedding_dim
        )

        # User temptation embeddings (b_j)
        # The first component of b_j is fixed to 1.
        self.user_temptation = nn.Embedding(
            num_users, embedding_dim - 1
        )

        # Recipe embeddings (x_i and y_i)
        self.recipe_enrichment = nn.Embedding(
            num_recipes, embedding_dim
        )
        self.recipe_temptation = nn.Embedding(
            num_recipes, embedding_dim
        )

        # User-specific raw parameters
        self.lambda_f_raw = nn.Embedding(num_users, 1)
        self.lambda_c_raw = nn.Embedding(num_users, 1)

        # Shared outside-option parameters
        self.mu = nn.Parameter(torch.tensor(0.0))
        self.sigma_raw = nn.Parameter(torch.tensor(0.5))

        # Small initialization for embeddings
        nn.init.normal_(self.user_enrichment.weight, std=0.01)
        nn.init.normal_(self.user_temptation.weight, std=0.01)
        nn.init.normal_(self.recipe_enrichment.weight, std=0.01)
        nn.init.normal_(self.recipe_temptation.weight, std=0.01)

    def get_user_weights(self, user_ids):
        """
        Enforce 0 < lambda_C < lambda_F < 1.
        """

        lambda_f = torch.sigmoid(
            self.lambda_f_raw(user_ids)
        )

        lambda_c = lambda_f * torch.sigmoid(
            self.lambda_c_raw(user_ids)
        )

        return lambda_f, lambda_c

    def forward(
        self,
        user_ids,
        recipe_ids,
        nutrition_scores,
        outside_enrichment
    ):
        """
        Args:
            user_ids: User indices.
            recipe_ids: Recipe indices.
            nutrition_scores: h_j(i), nutrition-based score.
            outside_enrichment: Expected enrichment of the
                                outside option E[u_j(o)].

        Returns:
            Dictionary containing:
            - enrichment
            - temptation
            - choice_score
            - predicted_rating
            - p_choose
            - expected_enrichment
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

        # Enrichment: u_j(i) = h_j(i) + a_j^T x_i
        enrichment_correction = torch.sum(a * x, dim=-1)

        enrichment = nutrition_scores + enrichment_correction

        # Temptation: v_j(i) = b_j^T y_i
        temptation = torch.sum(b * y, dim=-1)

        # User-specific weights
        lambda_f, lambda_c = self.get_user_weights(user_ids)

        lambda_f = lambda_f.squeeze(-1)
        lambda_c = lambda_c.squeeze(-1)

        # Choice score:
        # C_j(i) = lambda_C * u_j(i) + (1-lambda_C) * v_j(i)
        choice_score = (
            lambda_c * enrichment
            + (1.0 - lambda_c) * temptation
        )

        # Predicted rating:
        # r_j(i) = f_rating(lambda_F*u + (1-lambda_F)*v)
        rating_score = (
            lambda_f * enrichment
            + (1.0 - lambda_f) * temptation
        )

        # Map rating score to the [1, 5] range.
        predicted_rating = 1.0 + 4.0 * torch.sigmoid(
            rating_score
        )

        # Outside-option standard deviation must be positive
        sigma = F.softplus(self.sigma_raw) + 1e-6

        # Probability of choosing the recipe:
        # P = Phi((C_j(i)-mu)/sigma)
        z = (choice_score - self.mu) / sigma
        p_choose = torch.special.ndtr(z)

        # Expected enrichment consumed:
        # P*u_j(i) + (1-P)*E[u_j(o)]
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
