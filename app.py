"""TRACE Lite: интерфейс аналитика."""
import json
import hashlib
import io
import os
from pathlib import Path
import networkx as nx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
import ai_service as ai

st.set_page_config(page_title="TRACE Lite", page_icon="🔎", layout="wide")
load_dotenv()

DISPLAY_COLUMNS = {
    "transaction_id": "Операция",
    "timestamp": "Дата и время",
    "sender_account": "Счёт отправителя",
    "receiver_account": "Счёт получателя",
    "amount": "Сумма, ₸",
    "channel": "Канал",
    "city": "Город",
    "sender_account_age_days": "Возраст счёта, дней",
    "risk_score": "Риск, 0–100",
    "level": "Уровень",
    "reasons": "Причины риска",
    "account": "Счёт",
    "on_review": "На проверке",
    "direction": "Направление",
}
CRYPTO_COLUMNS = ["event_type", "timestamp", "bank_account", "wallet", "other_wallet",
                  "asset", "amount", "direction"]


def load_crypto_csv(source) -> pd.DataFrame:
    """Load the optional synthetic bank-wallet bridge and wallet transfer CSV."""
    try:
        frame = pd.read_csv(source, dtype=str, encoding="utf-8-sig").fillna("")
    except Exception as exc:
        raise ValueError("Не удалось прочитать крипто-CSV. Нужен файл UTF-8 с запятыми.") from exc
    missing = [column for column in CRYPTO_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("В крипто-CSV нет колонок: " + ", ".join(missing))
    frame = frame[CRYPTO_COLUMNS].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="%Y-%m-%d %H:%M:%S")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    valid_types = {"bank_link", "crypto_transfer"}
    if frame.empty or frame["timestamp"].isna().any() or frame["amount"].isna().any() \
            or (frame["amount"] <= 0).any() or not set(frame["event_type"]).issubset(valid_types):
        raise ValueError("Проверьте тип события, дату и положительную сумму в крипто-CSV.")
    bank_link = frame["event_type"] == "bank_link"
    transfer = frame["event_type"] == "crypto_transfer"
    if (frame.loc[bank_link, ["bank_account", "wallet", "direction"]] == "").any().any() \
            or not set(frame.loc[bank_link, "direction"]).issubset({"bank_to_wallet", "wallet_to_bank"}):
        raise ValueError("Для bank_link нужны bank_account, wallet и направление bank_to_wallet или wallet_to_bank.")
    if (frame.loc[transfer, ["wallet", "other_wallet"]] == "").any().any():
        raise ValueError("Для crypto_transfer нужны кошелёк отправителя и кошелёк получателя.")
    if (frame["asset"] == "").any():
        raise ValueError("Для каждой операции укажите asset (например, KZT или USDT).")
    return frame.sort_values("timestamp").reset_index(drop=True)


def label_as_bool(values: pd.Series) -> pd.Series | None:
    """Map common binary labels to booleans; reject unknown schemes instead of guessing."""
    positive = {"1", "true", "yes", "fraud", "suspicious", "positive", "мошенничество", "подозрительная"}
    negative = {"0", "false", "no", "normal", "legit", "negative", "обычная", "неподозрительная"}
    normalized = values.astype(str).str.strip().str.lower()
    if not set(normalized).issubset(positive | negative):
        return None
    return normalized.isin(positive)


def get_key() -> str:
    """Ключ из Secrets, затем из .env."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GEMINI_API_KEY", "")


@st.cache_data(show_spinner=False)
def cached_explain(facts: str, _api_key: str) -> dict:
    """Кэш ответа модели по фактам."""
    return ai.explain(facts, _api_key)


@st.cache_data(show_spinner=False)
def cached_analysis(file_bytes: bytes):
    """Reuse parsed/scored content on ordinary Streamlit reruns."""
    frame = ai.load_csv(io.BytesIO(file_bytes))
    split_patterns = ai.find_split_merges(frame)
    tx, accounts, paths = ai.score(frame, split_patterns=split_patterns)
    path_ids = [[row.transaction_id for row in path] for path in paths]
    pattern_ids = [{"sender": pattern["sender"], "target": pattern["target"],
                    "middle_accounts": pattern["middle_accounts"],
                    "feed_id": pattern["feed"].transaction_id,
                    "event_ids": [row.transaction_id for row in pattern["events"]]}
                   for pattern in split_patterns]
    return tx, accounts, path_ids, pattern_ids


@st.cache_data(show_spinner=False)
def cached_pattern_scenarios(file_bytes: bytes):
    """Replay the custom transit rule under three transparent threshold profiles."""
    frame = ai.load_csv(io.BytesIO(file_bytes))
    return ai.compare_split_scenarios(frame)


def call_ai(facts: str, attempts: int | None = None) -> dict | None:
    """Вызов AI с лимитом на сессию и понятной ошибкой."""
    key = get_key()
    if not key:
        st.error("Нет ключа GEMINI_API_KEY. Оценки и граф работают без него.")
    elif st.session_state.get("calls", 0) >= 10:
        st.error("Достигнут лимит: 10 запросов к AI за сессию.")
    else:
        st.session_state["calls"] = st.session_state.get("calls", 0) + 1
        try:
            with st.spinner("Запрос к Gemini…"):
                return ai.explain(facts, key, attempts) if attempts else cached_explain(facts, key)
        except Exception as exc:
            code = getattr(exc, "code", type(exc).__name__)
            st.error(f"AI сейчас недоступен (код: {code}). Проверьте ключ и лимит, повторите позже.")
    return None


st.title("🔎 TRACE Lite")
st.write("Помогает банковскому аналитику найти подозрительные переводы и цепочки посредников.")
st.info("Риск-скор — подсказка, где проверить внимательнее, а не обвинение. Решение принимает человек.")
with st.sidebar:
    upload = st.file_uploader("CSV с транзакциями", type="csv")
    if st.button("Загрузить тестовый пример", type="primary"):
        st.session_state["demo"] = True
    hops = st.radio("Соседи на графе, шагов", [1, 2], horizontal=True)
    if st.button("Проверить подключение"):
        test = json.dumps([{"id": "T0", "reasons": "проверка связи"}])
        if call_ai(test, attempts=1):
            st.success("Gemini отвечает.")
    st.caption("1. Загрузите файл. 2. Откройте «Риски». 3. Выберите счёт на вкладке «Граф». "
               "Демо-данные вымышленные.")

source = upload or (Path(__file__).parent / "transactions.csv" if st.session_state.get("demo") else None)
if source is None:
    st.write("Загрузите CSV или нажмите «Загрузить тестовый пример».")
    st.stop()
try:
    file_bytes = upload.getvalue() if upload else source.read_bytes()
    fingerprint = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state.get("dataset_fingerprint") != fingerprint:
        st.session_state["dataset_fingerprint"] = fingerprint
        st.session_state["marked"] = set()
        st.session_state["marked_ops"] = set()
        st.session_state.pop("picked", None)
        st.session_state.pop("account", None)
        st.session_state.pop("ai_note_account", None)
    tx, accounts, path_ids, pattern_ids = cached_analysis(file_bytes)
    rows_by_id = {row.transaction_id: row for row in tx.itertuples(index=False)}
    paths = [[rows_by_id[operation_id] for operation_id in path] for path in path_ids]
    split_patterns = [{"sender": pattern["sender"], "target": pattern["target"],
                       "middle_accounts": pattern["middle_accounts"],
                       "feed": rows_by_id[pattern["feed_id"]],
                       "events": [rows_by_id[operation_id] for operation_id in pattern["event_ids"]]}
                      for pattern in pattern_ids]
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

marked: set = st.session_state.setdefault("marked", set())
marked_ops: set = st.session_state.setdefault("marked_ops", set())
data_tab, risk_tab, graph_tab, quality_tab, crypto_tab, scenario_tab = st.tabs(
    ["Данные", "Риски", "Граф", "Качество", "Крипто-связи", "Сценарии"]
)
with data_tab:
    a, b, c = st.columns(3)
    a.metric("Транзакций", len(tx))
    b.metric("Счетов", len(accounts))
    c.metric("Общая сумма", f"{tx.amount.sum():,.0f} ₸".replace(",", " "))
    st.dataframe(tx[ai.COLUMNS].rename(columns=DISPLAY_COLUMNS), hide_index=True)
with risk_tab:
    st.write(f"Высокий риск (70–100): {(tx.risk_score >= 70).sum()} операций.")
    with st.expander("Свой признак: дробление и повторный сбор средств"):
        st.write("Это собственное трёхэтапное правило TRACE Lite: крупный входящий перевод → "
                 "дробление минимум на 3 счёта → сбор переводов от посредников на общего получателя. "
                 "Проверяется не только скорость: сумма дробления и сумма сбора должны сохранять "
                 "70–130% предыдущего этапа, а каждая ветвь — 50–150%.")
        st.caption("Пример из демо: T000803 — 900 000 ₸ на распределитель; T000804–T000806 — "
                   "873 000 ₸ трём посредникам; T000808–T000810 — 846 900 ₸ общему получателю. "
                   "Сохраняется около 97% на каждом этапе. Это повод проверить цепочку, не доказательство нарушения.")
    st.subheader("Операции")
    ranked = tx.sort_values("risk_score", ascending=False)[
        ["transaction_id", "risk_score", "level", "reasons", "sender_account", "receiver_account", "amount"]]
    st.caption("Выберите одну или несколько операций слева. Вкладка «Граф» откроет счёт отправителя первой выбранной операции.")
    # Причины остаются видимыми в таблице; выбранная операция также раскрывается ниже целиком.
    picked = st.dataframe(
        ranked.rename(columns=DISPLAY_COLUMNS), hide_index=True,
        column_config={"Причины риска": st.column_config.TextColumn("Причины риска", width="large")},
        on_select="rerun", selection_mode="multi-row", key=f"risk_operations_{fingerprint}",
    ).selection.rows
    if picked and st.session_state.get("picked") != picked[0]:
        st.session_state["account"] = ranked.sender_account.iloc[picked[0]]
    st.session_state["picked"] = picked[0] if picked else None
    if picked:
        selected_rows = ranked.iloc[list(picked)]
        st.caption(f"Выбрано операций: {len(selected_rows)}")
        for selected in selected_rows.itertuples():
            st.markdown(f"**Причины риска для операции {selected.transaction_id}**")
            st.info(selected.reasons)
        selected_ids = set(selected_rows.transaction_id)
        st.button("Отметить выбранные операции", on_click=marked_ops.update, args=(selected_ids,))
        st.button("Снять отметку с выбранных", on_click=marked_ops.difference_update, args=(selected_ids,))
        st.success(f"Откройте вкладку «Граф»: там счёт {st.session_state.get('account')} и его цепочки.")
        selected_csv = tx[tx.transaction_id.isin(selected_ids)].to_csv(index=False)
        st.download_button("Скачать выбранные операции", selected_csv,
                           "selected_transactions.csv", "text/csv")
    if marked_ops:
        st.write("Операции на проверке: " + ", ".join(sorted(marked_ops)))
        st.download_button("Скачать отмеченные операции",
                           tx[tx.transaction_id.isin(marked_ops)].to_csv(index=False),
                           "marked_operations.csv", "text/csv")
    st.subheader("Счета")
    st.caption("Отмечайте счёт для проверки на вкладке «Граф». Полные причины показаны там же.")
    st.dataframe(accounts.rename(columns=DISPLAY_COLUMNS), hide_index=True,
                 column_config={"Причины риска": st.column_config.TextColumn("Причины риска", width="large")})
    st.download_button("Скачать results.csv",
                       tx.sort_values("transaction_id")[["transaction_id", "risk_score"]].to_csv(index=False),
                       "results.csv", "text/csv")
with graph_tab:
    account = st.selectbox("Счёт (сначала самые рискованные)", accounts.account.tolist(), key="account")
    row = accounts[accounts.account == account].iloc[0]
    st.markdown(f"**{row.risk_score}/100 · {row.level} риск**")
    st.info(row.reasons)
    if account in marked:
        st.button("Снять отметку", on_click=marked.discard, args=(account,))
    else:
        st.button("Отметить для проверки", on_click=marked.add, args=(account,))
    if marked:
        st.write("Отмечены: " + ", ".join(sorted(marked)))
        st.download_button("Скачать отметки", "account\n" + "\n".join(sorted(marked)), "marked.csv")
    own = [p for p in paths if any(account in (r.sender_account, r.receiver_account) for r in p)]
    for p in own[:5]:
        route = " → ".join([p[0].sender_account] + [r.receiver_account for r in p])
        st.write(f"Цепочка: {route} ({', '.join(r.transaction_id for r in p)})")
    related_splits = [pattern for pattern in split_patterns
                      if account in {pattern["sender"], pattern["target"], *pattern["middle_accounts"]}
                      or pattern["feed"].sender_account == account]
    for pattern in related_splits:
        route = (f"{pattern['feed'].sender_account} → {pattern['sender']} → "
                 f"{' / '.join(pattern['middle_accounts'])} → {pattern['target']}")
        ids = ", ".join(row.transaction_id for row in pattern["events"])
        st.write(f"Схема дробления и сбора: {route} ({ids})")
    graph = nx.from_pandas_edgelist(tx, "sender_account", "receiver_account", create_using=nx.DiGraph)
    near = set(nx.ego_graph(graph, account, radius=hops, undirected=True))
    path_ids = {r.transaction_id for p in own for r in p}
    edges = tx[tx.sender_account.isin(near) & tx.receiver_account.isin(near)]
    edges = edges[(edges.sender_account == account) | (edges.receiver_account == account)
                  | (edges.risk_score >= 40) | (hops == 2)]
    split_ids = {row.transaction_id for pattern in related_splits for row in pattern["events"]}
    required_ids = path_ids | split_ids
    required_edges = tx[tx.transaction_id.isin(required_ids)]
    edges = pd.concat([edges, required_edges]).drop_duplicates("transaction_id")
    direct_ids = set(tx.loc[(tx.sender_account == account) | (tx.receiver_account == account), "transaction_id"])
    edges = edges.assign(chain=edges.transaction_id.isin(required_ids),
                         direct=(edges.sender_account == account) | (edges.receiver_account == account)).sort_values(
        ["direct", "chain", "risk_score"], ascending=False)
    required_mask = edges.transaction_id.isin(required_ids | direct_ids)
    required_edges = edges[required_mask]
    shown = {account, *required_edges.sender_account, *required_edges.receiver_account}
    pool, chosen = edges[~required_mask], []
    while len(chosen) < 60 - len(required_edges):
        touch = pool[(pool.sender_account.isin(shown) | pool.receiver_account.isin(shown))
                     & ~pool.index.isin(chosen)]
        if touch.empty:
            break
        chosen.append(touch.index[0])
        shown |= {touch.sender_account.iloc[0], touch.receiver_account.iloc[0]}
    extra_edges = pool.loc[chosen]
    edges = pd.concat([required_edges, extra_edges]).sort_values(
        ["direct", "chain", "risk_score"], ascending=False)
    score_of = dict(zip(accounts.account, accounts.risk_score))
    dot = ["digraph{rankdir=LR; bgcolor=\"#0e1117\"; graph[fontname=Arial]; "
           "node[style=filled,shape=box,fontname=Arial,fontcolor=\"#101820\"]; "
           "edge[fontname=Arial,fontcolor=\"#f2f4f8\"]"]
    roles = {}
    for p in related_splits:
        roles.update({m: "посредник" for m in p["middle_accounts"]})
        roles.update({p["feed"].sender_account: "источник", p["sender"]: "распределитель",
                      p["target"]: "сборщик"})
    for n in sorted({*edges.sender_account, *edges.receiver_account}):
        color = "salmon" if score_of[n] >= 70 else "khaki" if score_of[n] >= 40 else "lightgrey"
        sends, gets = n in set(edges.sender_account), n in set(edges.receiver_account)
        role = "посредник" if sends and gets else "отправитель" if sends else "получатель"
        role = roles.get(n, role)
        dot.append(f"{json.dumps(n)}[label={json.dumps(n + chr(10) + role, ensure_ascii=False)},fillcolor={color},penwidth={3 if n == account else 1}]")
    for r in edges.itertuples():
        dot.append(f"{json.dumps(r.sender_account)}->{json.dumps(r.receiver_account)}"
                   f"[label={json.dumps(f'{r.timestamp:%d.%m %H:%M}' + chr(10) + f'{r.amount:,.0f} ₸', ensure_ascii=False)},color={'red' if r.chain else 'gray'}]")
    st.graphviz_chart("\n".join(dot) + "}")
    st.caption("Красный узел — высокий риск, жёлтый — средний, серый — низкий. Красные стрелки — цепочка. "
               "Роли — по переводам на этом графе. Все прямые переводы показаны, прочие ограничены.")
    with st.expander("Найти сообщества связанных счетов"):
        community_graph = nx.from_pandas_edgelist(tx, "sender_account", "receiver_account", create_using=nx.Graph)
        communities = sorted(nx.community.louvain_communities(community_graph, seed=17),
                             key=lambda group: (-len(group), sorted(group)[0]))
        community_rows = []
        for idx, members in enumerate(communities, start=1):
            risky = sorted((member for member in members if score_of.get(member, 0) >= 70),
                           key=lambda member: (-score_of[member], member))
            community_rows.append({
                "Группа": f"Группа {idx}",
                "Счетов": len(members),
                "Счетов с высоким риском": len(risky),
                "Примеры счетов": ", ".join(risky[:5]) or "нет",
            })
        st.write(f"Найдено групп: {len(communities)}. Это группы связей в транзакциях, не доказательство общего владельца.")
        st.dataframe(pd.DataFrame(community_rows), hide_index=True)
        community_csv = pd.DataFrame([
            {"community": f"Группа {idx}", "account": member, "risk_score": score_of.get(member, 0)}
            for idx, members in enumerate(communities, start=1) for member in sorted(members)
        ]).to_csv(index=False)
        st.download_button("Скачать сообщества CSV", community_csv, "account_communities.csv", "text/csv")
    st.write("Операции счёта по времени")
    account_operations = tx[(tx.sender_account == account) | (tx.receiver_account == account)].copy()
    account_operations.insert(0, "focus_account", account)
    account_operations.insert(1, "direction", account_operations.sender_account.map(
        lambda sender: "исходящий" if sender == account else "входящий"))
    st.dataframe(account_operations[["timestamp", "transaction_id", "direction", "sender_account",
                                    "receiver_account", "amount", "risk_score", "reasons"]]
        .rename(columns={**DISPLAY_COLUMNS, "focus_account": "Счёт"}), hide_index=True)
    st.download_button("Скачать отчёт по счёту CSV", account_operations.to_csv(index=False),
                       f"account_report_{account}.csv", "text/csv")
    if st.button("Объясни этот счёт"):
        note = call_ai(ai.build_facts(tx, account, paths, split_patterns))
        if note:
            st.session_state["ai_note"] = note
            st.session_state["ai_note_account"] = account
    saved_note = st.session_state.get("ai_note")
    if saved_note and st.session_state.get("ai_note_account") == account:
        st.warning("Черновик AI для аналитика, проверьте по операциям.")
        st.text(saved_note["summary"])
        st.text("\n".join("• " + item for item in saved_note["what_to_check"]))
        st.caption(f"Операции: {', '.join(saved_note['transaction_ids'])}. Модель: {saved_note['model']}")

with quality_tab:
    st.subheader("Метрики качества правил")
    label_col = next((col for col in ("label", "is_suspicious", "is_fraud") if col in tx.columns), None)
    if label_col is None:
        st.info("Для precision и recall нужен CSV с колонкой разметки: label, is_suspicious или is_fraud. "
                "В демо-разметки нет, поэтому метрики не выдумываем.")
    else:
        truth = label_as_bool(tx[label_col])
        if truth is None:
            st.warning("Не удалось распознать значения разметки. Используйте 0/1, true/false, "
                       "normal/suspicious или обычная/подозрительная.")
        else:
            predicted = tx.risk_score >= 70
            tp = int((predicted & truth).sum())
            fp = int((predicted & ~truth).sum())
            fn = int((~predicted & truth).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            a, b, c = st.columns(3)
            a.metric("Precision", f"{precision:.1%}")
            b.metric("Recall", f"{recall:.1%}")
            c.metric("Порог высокого риска", "70")
            st.caption(f"TP: {tp} · FP: {fp} · FN: {fn}. Положительный класс — подозрительная операция.")

with crypto_tab:
    st.subheader("Связи банковских счетов и криптокошельков")
    st.write("Загрузите CSV с банковскими связями и переводами между кошельками. "
             "Можно использовать приложенный вымышленный пример.")
    crypto_upload = st.file_uploader("CSV крипто-связей", type="csv", key="crypto_upload")
    crypto_source = crypto_upload or (Path(__file__).parent / "crypto_transactions.csv"
                                      if st.session_state.get("demo") else None)
    st.caption("Демо-связи полностью синтетические. Связь в графе не доказывает, кто владеет кошельком.")
    if crypto_source is None:
        st.info("Сначала загрузите транзакции или включите тестовый пример, затем добавьте крипто-CSV.")
    else:
        try:
            if crypto_upload:
                crypto_upload.seek(0)
            crypto = load_crypto_csv(crypto_source)
        except ValueError as exc:
            st.error(str(exc))
        else:
            default_index = accounts.account.tolist().index(account) if account in accounts.account.tolist() else 0
            crypto_account = st.selectbox("Банковский счёт для поиска связи", accounts.account.tolist(),
                                          index=default_index, key="crypto_account")
            info = accounts[accounts.account == crypto_account].iloc[0]
            st.info(f"{info.risk_score}/100 · {info.level} риск. {info.reasons}")
            link_graph = nx.DiGraph()
            edge_specs = []
            for event in crypto.itertuples(index=False):
                if event.event_type == "bank_link":
                    start, end = ((event.bank_account, event.wallet) if event.direction == "bank_to_wallet"
                                  else (event.wallet, event.bank_account))
                else:
                    start, end = event.wallet, event.other_wallet
                edge_specs.append((start, end, event))
                link_graph.add_edge(start, end)
            if crypto_account not in link_graph:
                st.info("В этом файле нет прямой записи для выбранного счёта.")
            else:
                nearby = set(nx.ego_graph(link_graph, crypto_account, radius=2, undirected=True))
                shown_positions = [idx for idx, (start, end, _) in enumerate(edge_specs)
                                   if start in nearby and end in nearby]
                shown = [edge_specs[idx] for idx in shown_positions]
                dot = ["digraph{rankdir=LR; bgcolor=\"#0e1117\"; node[style=filled,fontname=Arial]; "
                       "edge[fontname=Arial,fontcolor=\"#f2f4f8\"]"]
                for node in sorted(nearby):
                    is_account = node in set(accounts.account)
                    fill = "salmon" if is_account and score_of.get(node, 0) >= 70 else "khaki" \
                        if is_account and score_of.get(node, 0) >= 40 else "lightgrey" if is_account else "lightblue"
                    role = "банковский счёт" if is_account else "криптокошелёк"
                    dot.append(f"{json.dumps(node)}[label={json.dumps(node + chr(10) + role, ensure_ascii=False)},"
                               f"shape={'box' if is_account else 'ellipse'},fillcolor={fill},"
                               f"penwidth={3 if node == crypto_account else 1}]")
                for start, end, event in shown:
                    label = f"{event.amount:,.0f} {event.asset}"
                    dot.append(f"{json.dumps(start)}->{json.dumps(end)}[label={json.dumps(label, ensure_ascii=False)},"
                               f"color={'red' if crypto_account in (start, end) else 'gray'}]")
                st.graphviz_chart("\n".join(dot) + "}")
                display_crypto = crypto.iloc[shown_positions][
                    ["timestamp", "event_type", "bank_account", "wallet", "other_wallet",
                     "amount", "asset", "direction"]].rename(columns={
                    "timestamp": "Дата и время", "event_type": "Тип события", "bank_account": "Счёт",
                    "wallet": "Кошелёк", "other_wallet": "Следующий кошелёк", "amount": "Сумма",
                    "asset": "Актив", "direction": "Направление",
                })
                st.dataframe(display_crypto, hide_index=True)

with scenario_tab:
    st.subheader("Лаборатория сценариев TRACE")
    st.write("Сравните, как собственный признак «дробление и сбор» меняет находки при "
             "строгих, текущих и поисковых настройках. Это анализ чувствительности, "
             "а не оценка точности: без разметки нельзя посчитать ложные тревоги.")
    scenario_results = cached_pattern_scenarios(file_bytes)
    scenario_cols = st.columns(3)
    for col, item in zip(scenario_cols, scenario_results):
        col.metric(item["scenario"], f"{item['pattern_count']} схем",
                   f"{len(item['operation_ids'])} операций")
    baseline = next(item for item in scenario_results if item["scenario"] == "Текущий")
    baseline_ids = set(baseline["operation_ids"])
    rows = []
    for item in scenario_results:
        current_ids = set(item["operation_ids"])
        rows.append({"Сценарий": item["scenario"], "Найдено схем": item["pattern_count"],
                     "Операций в схемах": len(current_ids),
                     "Новые операции к текущему": ", ".join(sorted(current_ids - baseline_ids)) or "—",
                     "Пропущены относительно текущего": ", ".join(sorted(baseline_ids - current_ids)) or "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    strict = next(item for item in scenario_results if item["scenario"] == "Строгий")
    strict_keys = {(p["feed_id"], p["target"]) for p in strict["examples"]}
    removed = [p for p in baseline["examples"] if (p["feed_id"], p["target"]) not in strict_keys]
    if removed:
        example = removed[0]
        st.info(f"Пример чувствительности: строгий режим не показывает схему от {example['feed_id']} "
                f"к {example['target']}; он ограничивает сбор 30 минутами и сужает допуск по суммам. "
                f"Текущий режим показывает {len(example['ids'])} операций: "
                f"{', '.join(example['ids'])}.")
    with st.expander("Детали найденных схем"):
        for item in scenario_results:
            st.markdown(f"**{item['scenario']}**")
            if not item["examples"]:
                st.caption("При этих настройках схем не найдено.")
            for example in item["examples"]:
                route = (f"{example['source']} → {example['distributor']} → "
                         f"{example['intermediaries']} посредников → {example['target']}")
                st.write(f"{route}. Вход: {example['feed_amount']:,} ₸; "
                         f"дробление: {example['split_amount']:,} ₸; "
                         f"сбор: {example['merge_amount']:,} ₸. "
                         f"Операции: {', '.join(example['ids'])}.".replace(",", " "))
    st.caption("Сценарии не меняют риск-оценки, отметки аналитика или results.csv.")
