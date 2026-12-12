
import pytest
from pydantic import ValidationError

from src.ticket_benchmark import (
    TicketClassification,
    calculate_metrics,
    calculate_cost,
    LABELS
)


@pytest.mark.parametrize("label", LABELS)
def test_valid_categories(label):

    result = TicketClassification(
        category=label
    )

    assert result.category == label


def test_invalid_category():

    with pytest.raises(ValidationError):

        TicketClassification(
            category="Marketing"
        )


def test_perfect_accuracy():

    metrics = calculate_metrics(
        LABELS,
        LABELS
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_incorrect_predictions():

    metrics = calculate_metrics(
        LABELS,
        ["Billing"] * 4
    )

    assert metrics["accuracy"] == 0.25


def test_cost_calculation():

    cost = calculate_cost(
        1_000_000,
        1_000_000
    )

    assert cost == pytest.approx(1.75)


def test_zero_token_cost():

    assert calculate_cost(0, 0) == 0.0
