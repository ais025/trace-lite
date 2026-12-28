# TRACE Lite

TRACE Lite is a synthetic-data prototype for transaction review. It assigns a rule-based risk score from 0 to 100, shows the reasons, traces connected transfers, and can prepare an AI draft for an analyst.

## What the app does

- Validates uploaded transaction CSV files and shows transaction count, account count, and total amount.
- Scores transactions and accounts with explanations. Analysts can select, mark, and download operations for review.
- Finds transfer chains and rings, and detects a custom split-and-collect pattern: a substantial incoming transfer, several outgoing branches, then transfers from those branches to one destination with comparable totals.
- Shows direct and one- or two-step account links. The graph labels source, distributor, intermediaries, and collector when a split-and-collect pattern is found. Connected account communities can be downloaded as CSV.
- Calculates precision and recall only when the uploaded file contains a recognized ground-truth label column.
- Shows synthetic bank-to-wallet links and wallet transfers from a separate crypto CSV.
- Can ask Gemini for a short draft based on up to 15 operations. The draft is marked for analyst review, and its operation references and numeric amounts are checked against the supplied facts.

## Run on Windows

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

For Linux/macOS:

```text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Add `GEMINI_API_KEY` to `.env` for local AI drafts. In Streamlit Community Cloud, add the key under the app's Settings / Secrets. The rest of the app works without a key. Never commit `.env` or `secrets.toml`.

## Demo walkthrough

1. Select **Загрузить тестовый пример**. The example uses the synthetic `transactions.csv` file.
2. Open **Риски**, select multiple operations, review their reasons, mark them if needed, and download the selected operations.
3. Open **Граф** to inspect the account's chains, two-step neighborhood, and connected communities. Try the account report download and AI draft when a key is configured.
4. Open **Качество**. The bundled demo has no ground-truth labels, so the app explains why precision and recall are unavailable instead of inventing them.
5. Open **Крипто-связи**. The bundled `crypto_transactions.csv` is synthetic and includes bank-to-wallet and wallet-to-wallet events.

## Input data

The transaction CSV must contain:

```text
transaction_id,timestamp,sender_account,receiver_account,amount,channel,city,sender_account_age_days
```

Dates use `YYYY-MM-DD HH:MM:SS`; supported years are 2000 through 2100. Amounts must be positive finite numbers, account ages must be non-negative whole numbers, transaction IDs must be unique, and files are limited to 20,000 rows. Optional ground-truth columns are `label`, `is_suspicious`, or `is_fraud`.

The optional crypto CSV must contain:

```text
event_type,timestamp,bank_account,wallet,other_wallet,asset,amount,direction
```

`bank_link` connects a bank account and wallet, with `bank_to_wallet` or `wallet_to_bank` direction. `crypto_transfer` connects `wallet` to `other_wallet`. Asset amounts are shown in their stated units; the app does not convert between currencies or tokens.

## Scoring rules

The thresholds are expert-selected for the synthetic demo, not calibrated probabilities. Multiple independent findings can add five points each, capped at 100.

| Finding | Example condition | Base score |
|---|---|---:|
| Ring | Large transfers return to the starting account | 90 |
| Split and collect (custom rule) | Large incoming amount, 3+ branches within 30 minutes, then comparable amounts converge within two hours | 92 |
| Chain | 3+ transfers of at least 100,000 ₸, up to six hours apart, amounts 90–102% of the prior transfer | 85 |
| Near-threshold series | 3+ transfers in a day just below a round threshold | 80 |
| Night series | 4+ recipients within 30 minutes between 00:00 and 06:00 | 75 |
| New account and large transfer | Account younger than 30 days and amount at least 200,000 ₸ | 70 |
| Amount spike | At least 200,000 ₸ and at least eight times the sender's median | 45 |
| Single night transfer | Between 00:00 and 06:00 | 20 |

City and channel do not affect the score. Sender-only rules are not attributed to a recipient's account score. The score is a review priority, not a finding of fraud.

## AI and privacy

The Gemini request contains operation IDs, timestamps, amounts, directions, risk scores, and risk reasons for up to 15 operations. Account IDs and cities are omitted; account-like identifiers in reasons are redacted. The app checks that cited operation IDs belong to the supplied facts and that numeric amounts in the answer are present in those facts. Number words are not covered by the numeric check, so the AI text remains a draft and must be reviewed.

## Limitations and ethical use

- A night-time salary or benefit batch may look unusual even when it is legitimate.
- A vehicle purchase, loan repayment, or planned business payment can look like an amount spike, chain, or ring.
- Slow schemes with pauses longer than six hours can be missed by the chain rule.
- A connected graph or community shows a transaction relationship, not shared ownership or wrongdoing.
- The included data is synthetic. There is no labelled validation set, so real-world precision and recall are unknown.
- Do not use the score alone to accuse a person, freeze funds, or make a final decision. A human analyst reviews the underlying operations.

## Project files

- `app.py` — Streamlit interface, selection, marking, exports, graph, quality metrics, and crypto view.
- `ai_service.py` — CSV validation, scoring rules, path and split-pattern detection, and Gemini safeguards.
- `transactions.csv` — synthetic transaction demo.
- `results.csv` — operation-level scores for the bundled demo.
- `crypto_transactions.csv` — synthetic bank-wallet example.
- `TRACE_Lite_report.pdf` — short overview with the custom-rule example, AI/privacy handling, and limitations.
- `DEMO_SCRIPT.md` — a short recording plan for the live walkthrough.
- `.env.example` — local key template. Do not add a real `.env` to GitHub.

## Verification

Run the local checks with `python -m unittest discover -s tests -v`. The checks cover score agreement with `results.csv`, explanations for scored accounts, account-ID redaction in AI facts, the bundled split-and-collect example, a small-payment prelude case, out-of-range dates, non-finite amounts, and app syntax. They do not call Gemini or measure real-world fraud accuracy.
