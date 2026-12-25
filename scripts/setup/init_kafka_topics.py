"""Bootstrap VIGILIA Kafka topics and DLQs from infrastructure/kafka/topics.yml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_topic_specs(config_path: Path) -> list[dict[str, Any]]:
    """Load topic + DLQ definitions from YAML."""
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    retention_ms = str(data.get("retention_ms_default", 604800000))
    specs: list[dict[str, Any]] = []
    for item in data.get("topics", []):
        specs.append(
            {
                "name": item["name"],
                "partitions": int(item["partitions"]),
                "replication_factor": int(item["replication_factor"]),
                "retention_ms": retention_ms,
            }
        )
        if dlq := item.get("dlq"):
            specs.append(
                {
                    "name": dlq,
                    "partitions": 1,
                    "replication_factor": int(item["replication_factor"]),
                    "retention_ms": retention_ms,
                }
            )
    return specs


def create_topics(bootstrap_servers: str, config_path: Path) -> None:
    """Create declared topics using confluent_kafka AdminClient."""
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    specs = load_topic_specs(config_path)
    new_topics = [
        NewTopic(
            topic=s["name"],
            num_partitions=s["partitions"],
            replication_factor=s["replication_factor"],
            config={"retention.ms": s["retention_ms"]},
        )
        for s in specs
    ]
    futures = admin.create_topics(new_topics)
    for topic, future in futures.items():
        try:
            future.result()
            print(f"Created topic: {topic}")
        except Exception as exc:
            print(f"Topic '{topic}' skipped or failed: {exc}")


if __name__ == "__main__":
    servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    create_topics(servers, Path("infrastructure/kafka/topics.yml"))
