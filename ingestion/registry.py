import pandas as pd
import re


def normalize_entity_name(name: str) -> str:
    """
    Normalize entity name for internal matching.
    - Lowercase
    - Replace underscores with space
    - Remove special characters
    - Remove extra spaces
    """
    name = name.lower()
    name = name.replace("_", " ")
    name = re.sub(r"[^\w\s]", "", name)  # remove special characters
    name = re.sub(r"\s+", " ", name).strip()
    return name


def build_entity_registry(df: pd.DataFrame) -> dict:
    """
    Converts wide canonical dataframe into entity-based registry.

    Structure:

    {
        normalized_key: {
            "display_name": original_entity_name,
            "data": DataFrame(Period, Volume, Value),
            "available_metrics": ["Volume", "Value"]
        }
    }
    """

    registry = {}

    for col in df.columns:
        if col == "Period":
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        # Split entity and metric
        # Canonical format: 'Entity Name - Metric'
        # Flexible format:  treat the whole column as entity; use it as metric too
        if " - " in col:
            raw_entity_name, metric = col.split(" - ", 1)
        else:
            # e.g. 'EU_Snacks_Units' → entity='EU_Snacks_Units', metric='EU_Snacks_Units'
            raw_entity_name = col
            metric = col

        display_name = raw_entity_name.strip()
        normalized_key = normalize_entity_name(display_name)
        metric = metric.strip()

        # Initialize entity entry
        if normalized_key not in registry:
            registry[normalized_key] = {
                "display_name": display_name,
                "data": None,
                "available_metrics": []
            }

        # Extract relevant data
        temp_df = df[["Period", col]].copy()
        temp_df = temp_df.dropna(subset=[col])
        temp_df = temp_df.rename(columns={col: metric})

        # Merge metric into entity data
        if registry[normalized_key]["data"] is None:
            registry[normalized_key]["data"] = temp_df
        else:
            registry[normalized_key]["data"] = pd.merge(
                registry[normalized_key]["data"],
                temp_df,
                on="Period",
                how="outer"
            )

        # Track available metrics
        if metric not in registry[normalized_key]["available_metrics"]:
            registry[normalized_key]["available_metrics"].append(metric)

    return registry