"""Clean final-state descriptions for the WebShop outcome templates.

`WebAgentTextEnv` records what was visible where an episode ended. This module is
the only place that turns the record into text, so both templates see the same words.
"""

# Goal kept next to the outcome, and goal replaced by the outcome.
OUTCOME_TEMPLATES = ("webshop_goal_plus_state", "webshop_state_only")


def _product_lines(record):
    lines = [f"Selected {name}: {value}." for name, value in record["options"].items()]
    lines = lines or ["No product options were selected."]
    if record["price"]:
        lines.append(f"Displayed price: {record['price']}.")
    return lines


def describe_outcome(record):
    """State where a trajectory ended, reading only the named fields of the record."""
    if not record:
        raise ValueError(f"{' and '.join(OUTCOME_TEMPLATES)} need the outcome recorded by the WebShop environment.")
    page = record["page"]
    if page == "purchase":
        return "\n".join([f"The purchased product was: {record['title']}.", *_product_lines(record)])

    lines = ["No purchase was completed."]
    if page in ("product", "product_details"):
        kind = "product page" if page == "product" else "details page"
        lines += [f"The final page was the {kind} for: {record['title']}.", *_product_lines(record)]
    elif page == "results" and record["listed"]:
        lines.append("The final page was a list of search results showing:")
        lines += [f"- {item['title']} (displayed price {item['price']})" for item in record["listed"]]
    elif page == "results":
        lines.append("The final page was a list of search results with no products.")
    else:
        lines.append("The final page was the store's search page, with no product open.")
    return "\n".join(lines)
