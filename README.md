# Alpaca Paper Trader

Run a daily US equity strategy in an Alpaca paper account. The watchdog checks the market clock, generates target weights, reconciles positions, and submits eligible day market orders. A signal-only command lets you inspect the strategy before connecting a paper account.

## Install

Use Python 3.10 or later. From the repository root:

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run:

```sh
python -m pip install -r requirements.txt
python src/offline_signal.py --help
```

## Preview targets

```sh
python src/offline_signal.py --positions examples/positions.csv
```

This command downloads historical daily prices through yfinance and writes target weights, suggested changes and audit results under `reports/`. It works without Alpaca credentials. The example starts with a fictional $100,000 in cash and zero shares. The built-in strategy uses QQQ indicators to size an equally weighted basket of ten stocks and uses month-start equity to evaluate its monthly loss threshold.

## Run with your own paper account

1. Create `data/positions.csv` using the header in `examples/positions.csv`. Enter the current paper quantities and cash, plus the paper account's equity at the start of the month. Enter cash and month-start equity once, on the first data row. Update the snapshot for subsequent sessions. The signal generator uses this file even when the execution loop reads positions from Alpaca.
2. Set `ALPACA_PAPER_API_KEY_ID` and `ALPACA_PAPER_SECRET_KEY` in the environment of the process running the watchdog. Use keys from the paper account. The blank `.env.example` lists the names. The scripts read process environment variables directly.
3. Copy `config/alpaca_paper_order_submission_policy.yaml` to `config/paper.local.yaml`. When you are ready for automatic **paper orders**, set `safety.allow_order_execution` to `true` in the local copy. With `scope.auto_approve_strategy_target_orders: true`, eligible strategy targets are approved automatically.
4. Run the following command from the repository root.

```sh
python src/alpaca_market_open_watchdog.py --policy config/paper.local.yaml --positions data/positions.csv
```

Each invocation checks the clock once and exits. For unattended use, schedule this command with cron or Windows Task Scheduler during the US trading session. Set the working directory to the checkout and use its virtual environment's Python executable. The watchdog reads prior daily reports to avoid repeating a completed submission. Existing open orders and failed signal checks can block a new submission. After a timeout or partial submission, review the paper account orders before retrying. Monitor fills in Alpaca.

The broker host is `https://paper-api.alpaca.markets`. Account and order reports, execution logs, local policy overrides, holdings and data caches are ignored by Git. Keep those files local.

## Optional Kronos forecasts

The default strategy runs without model weights. To use the forecast overlay, install [Kronos](https://github.com/shiyu-coder/Kronos) under `third_party/Kronos` with its own Python environment and upstream dependencies. Download [Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini) and [Kronos-Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k) into corresponding directories under `third_party/Kronos/models/`. For the paper loop, enable `scope.use_kronos_overlay` in the local policy. For the signal-only command, set `kronos.enabled` in `config.yaml`. On macOS or Linux, set `kronos.python_executable` to `third_party/Kronos/.venv/bin/python` there. The upstream code and weights have their own license terms.

## Tests

```sh
python -m pip install pytest
python -m pytest -q
```

The tests run with synthetic inputs and simulated Alpaca responses. Project code is distributed under the [MIT License](LICENSE).
