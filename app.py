"""TRACE Lite: интерфейс аналитика."""
import json
import os
from pathlib import Path
import networkx as nx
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
}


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
    if upload:
        upload.seek(0)
    tx, accounts, paths = ai.score(ai.load_csv(source))
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

marked: set = st.session_state.setdefault("marked", set())
data_tab, risk_tab, graph_tab = st.tabs(["Данные", "Риски", "Граф"])
with data_tab:
    a, b, c = st.columns(3)
    a.metric("Транзакций", len(tx))
    b.metric("Счетов", len(accounts))
    c.metric("Общая сумма", f"{tx.amount.sum():,.0f} ₸".replace(",", " "))
    st.dataframe(tx[ai.COLUMNS].rename(columns=DISPLAY_COLUMNS), hide_index=True)
with risk_tab:
    st.write(f"Высокий риск (70–100): {(tx.risk_score >= 70).sum()} операций.")
    with st.expander("Свой признак: дробление и повторный сбор средств"):
        st.write("Система ищет крупные входящие переводы, последующее распределение средств "
                 "между несколькими счетами и новые крупные переводы от них на один общий счёт. "
                 "Такой рисунок может указывать на сложную цепочку посредников и помогает "
                 "аналитику выбрать операции для проверки.")
    st.subheader("Операции")
    ranked = tx.sort_values("risk_score", ascending=False)[
        ["transaction_id", "risk_score", "level", "reasons", "sender_account", "receiver_account", "amount"]]
    st.caption("Выберите одну или несколько операций слева. Вкладка «Граф» откроет счёт отправителя первой выбранной операции.")
    # Причины остаются видимыми в таблице; выбранная операция также раскрывается ниже целиком.
    picked = st.dataframe(
        ranked.rename(columns=DISPLAY_COLUMNS), hide_index=True,
        column_config={"Причины риска": st.column_config.TextColumn("Причины риска", width="large")},
        on_select="rerun", selection_mode="multi-row",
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
        selected_csv = tx[tx.transaction_id.isin(selected_ids)].to_csv(index=False)
        st.download_button("Скачать выбранные операции", selected_csv,
                           "selected_transactions.csv", "text/csv")
    st.subheader("Счета")
    st.caption("Полная причина риска для выбранного счёта показана на вкладке «Граф».")
    st.dataframe(accounts.drop(columns=["reasons"]).rename(columns=DISPLAY_COLUMNS), hide_index=True)
    st.download_button("Скачать results.csv",
                       tx.sort_values("transaction_id")[["transaction_id", "risk_score"]].to_csv(index=False),
                       "results.csv", "text/csv")
with graph_tab:
    account = st.selectbox("Счёт (сначала самые рискованные)", accounts.account.tolist(), key="account")
    row = accounts[accounts.account == account].iloc[0]
    st.markdown(f"**{row.risk_score}/100 · {row.level} риск**")
    st.info(row.reasons)
    if st.button("Отметить для проверки"):
        marked.add(account)
    if marked:
        st.write("Отмечены: " + ", ".join(sorted(marked)))
        st.download_button("Скачать отметки", "account\n" + "\n".join(sorted(marked)), "marked.csv")
    own = [p for p in paths if any(account in (r.sender_account, r.receiver_account) for r in p)]
    for p in own[:5]:
        route = " → ".join([p[0].sender_account] + [r.receiver_account for r in p])
        st.write(f"Цепочка: {route} ({', '.join(r.transaction_id for r in p)})")
    graph = nx.from_pandas_edgelist(tx, "sender_account", "receiver_account", create_using=nx.DiGraph)
    near = set(nx.ego_graph(graph, account, radius=hops, undirected=True))
    path_ids = {r.transaction_id for p in own for r in p}
    edges = tx[tx.sender_account.isin(near) & tx.receiver_account.isin(near)]
    direct = (edges.sender_account == account) | (edges.receiver_account == account)
    edges = edges[(edges.sender_account == account) | (edges.receiver_account == account)
                  | (edges.risk_score >= 40) | (hops == 2)]
    edges = edges.assign(chain=edges.transaction_id.isin(path_ids), direct=direct).sort_values(
        ["direct", "chain", "risk_score"], ascending=False)
    edges = edges.head(max(60, int(direct.sum())))  # прямые переводы счёта не обрезаются
    score_of = dict(zip(accounts.account, accounts.risk_score))
    dot = ["digraph{rankdir=LR; bgcolor=\"#0e1117\"; graph[fontname=Arial]; "
           "node[style=filled,shape=box,fontname=Arial,fontcolor=\"#101820\"]; "
           "edge[fontname=Arial,fontcolor=\"#f2f4f8\"]"]
    for n in sorted({*edges.sender_account, *edges.receiver_account}):
        color = "salmon" if score_of[n] >= 70 else "khaki" if score_of[n] >= 40 else "lightgrey"
        sends, gets = n in set(edges.sender_account), n in set(edges.receiver_account)
        role = "посредник" if sends and gets else "отправитель" if sends else "получатель"
        dot.append(f"{json.dumps(n)}[label={json.dumps(n + chr(10) + role, ensure_ascii=False)},fillcolor={color},penwidth={3 if n == account else 1}]")
    for r in edges.itertuples():
        dot.append(f"{json.dumps(r.sender_account)}->{json.dumps(r.receiver_account)}"
                   f"[label={json.dumps(f'{r.amount:,.0f} ₸', ensure_ascii=False)},color={'red' if r.chain else 'gray'}]")
    st.graphviz_chart("\n".join(dot) + "}")
    st.caption("Красный узел — высокий риск, жёлтый — средний, серый — низкий. Красные стрелки — цепочка. "
               "Роли — по переводам на этом графе. Все прямые переводы показаны, прочие ограничены.")
    st.write("Операции счёта по времени")
    st.dataframe(tx[(tx.sender_account == account) | (tx.receiver_account == account)][
        ["timestamp", "transaction_id", "sender_account", "receiver_account", "amount", "risk_score"]]
        .rename(columns=DISPLAY_COLUMNS), hide_index=True)
    if st.button("Объясни этот счёт"):
        note = call_ai(ai.build_facts(tx, account))
        if note:
            st.warning("Черновик AI для аналитика, проверьте по операциям.")
            st.text(note["summary"])
            st.text("\n".join("• " + s for s in note["what_to_check"]))
            st.caption(f"Операции: {', '.join(note['transaction_ids'])}. Модель: {note['model']}")
