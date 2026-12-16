# VXLM training data

Place a UTF-8 plain-text training corpus at `data/train.txt` to use the starter
training configuration.

Do not commit datasets by default. Before using any corpus, record its source,
licence, permitted uses, collection date, language, filtering steps, and known
limitations. Use only material whose terms permit the intended training use.
Remove personal or sensitive information where appropriate, and do not scrape
private accounts or restricted sources.

The first training script makes a deterministic 90/10 train/validation split.
This is a research baseline, not a production-grade data pipeline. A larger
project should use document-level deduplication and a separate held-out test set.
