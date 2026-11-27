from datetime import date, timedelta

from inventory_rl.__main__ import evaluate, step, train


def test_order_arrives_next_week_and_cannot_fill_current_demand():
    assert step(opening=3, order=10, demand=7) == (10, 0, 4, 22)


def test_heldout_demand_cannot_change_same_week_order_or_q_table():
    training = {"sku": [8, 10, 12, 9] * 6}
    table, returns = train(training, 30, 42)
    assert train(training, 30, 42) == (table, returns)
    before = {key: values.copy() for key, values in table.items()}
    weeks = [date(2024, 1, 1) + timedelta(weeks=index) for index in range(25)]
    ordinary = evaluate({"sku": training["sku"] + [7]}, weeks, 24, table)
    demand_jump = evaluate({"sku": training["sku"] + [70]}, weeks, 24, table)
    assert [row["order"] for row in ordinary] == [row["order"] for row in demand_jump]
    assert table == before
