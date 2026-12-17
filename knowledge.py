"""Agentic RAG knowledge base backed by persistent ChromaDB."""

from __future__ import annotations

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from config import CHROMA_DIR


TRAVEL_DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "doc_visa_eu",
        "topic": "візовий режим ЄС безвіз Шенген visa Schengen",
        "content": (
            "Візовий режим ЄС та безвіз (EU visa & Schengen rules): Для в'їзду до країн Шенгенської зони "
            "громадянам України з біометричним закордонним паспортом діє безвізовий режим до 90 днів "
            "протягом будь-якого 180-денного періоду. Паспорт має бути дійсним щонайменше 3 місяці після "
            "запланованої дати виїзду з ЄС. На кордоні прикордонники можуть попросити підтвердження "
            "бронювання житла, зворотний квиток та фінансову спроможність (зазвичай від 50–70 EUR на день)."
        ),
    },
    {
        "id": "doc_paris_attractions",
        "topic": "Париж Лувр Ейфелева вежа музеї Paris Louvre Eiffel Tower",
        "content": (
            "Пам'ятки Парижа — Лувр та Ейфелева вежа (Paris attractions, Louvre, Eiffel Tower): "
            "Лувр є найбільшим музеєм світу і зачинений щовівторка; стандартний онлайн-квиток коштує "
            "22 EUR, а відвідувачам до 18 років вхід безкоштовний. Ейфелева вежа працює щодня з ранку "
            "до пізнього вечора, квитки коштують від 14 до 35 EUR залежно від рівня підйому та ліфта. "
            "Квитки до обох пам'яток варто бронювати онлайн за 2–4 тижні, щоб уникнути черг."
        ),
    },
    {
        "id": "doc_paris_transport",
        "topic": "транспорт Парижа метро RER аеропорт Paris metro transport",
        "content": (
            "Громадський транспорт Парижа (Paris public transport, metro, RER): Паризьке метро налічує "
            "16 ліній і забезпечує зручний доїзд майже до кожної туристичної локації. Разовий квиток "
            "t+ коштує 2.50 EUR, а безлімітний проїзний Navigo Day Pass для зон 1–5 — близько 16 EUR на день. "
            "З аеропорту Шарль-де-Голль до центру міста найзручніше дістатися приміською електричкою RER B "
            "за 35–40 хвилин (квиток ~13 EUR)."
        ),
    },
    {
        "id": "doc_paris_budget",
        "topic": "бюджет проживання харчування Париж Paris accommodation food budget",
        "content": (
            "Бюджет проживання та харчування у Парижі (Paris budget, hotels, food): Середня вартість "
            "хостелу в Парижі становить 35–55 EUR за ніч, готелю 3* — 100–160 EUR, а готелю 4* — від 180 EUR. "
            "Додатково стягується міський туристичний податок (taxe de séjour) від 3 до 8 EUR з особи за ніч. "
            "Сніданок у пекарні (круасан і кава) коштує 6–10 EUR, а комплексний обід (formule midi) у бістро — 18–28 EUR."
        ),
    },
    {
        "id": "doc_seasonality",
        "topic": "найкращий час сезонність розпродажі best time travel seasons sales",
        "content": (
            "Найкращий час для подорожей Європою та сезони розпродажів (Best time to visit, seasons, sales): "
            "Оптимальними місяцями для відвідування Парижа, Риму та Барселони є квітень–червень та "
            "вересень–жовтень завдяки м'якій погоді та меншій кількості туристів. У липні та серпні в "
            "Південній Європі часто спека понад +33°C, а ціни на житло зростають на 30–50%. "
            "Офіційні сезони великих розпродажів у Франції та Італії проходять у січні та липні зі знижками до 70%."
        ),
    },
    {
        "id": "doc_rome_vatican",
        "topic": "Рим Ватикан Колізей дрес-код Rome Vatican Colosseum",
        "content": (
            "Рим та Ватикан — Колізей і музеї Ватикану (Rome & Vatican travel guide): Комбінований квиток "
            "до Колізею, Римського форуму та Палатину коштує 18 EUR і діє 24 години, але потребує "
            "іменного онлайн-бронювання заздалегідь. Музеї Ватикану та Сікстинська капела закриті по неділях "
            "(крім останньої неділі місяця, коли вхід безкоштовний). Для відвідування собору Святого Петра "
            "діє суворий дрес-код: плечі та коліна обов'язково мають бути прикриті."
        ),
    },
    {
        "id": "doc_barcelona_guide",
        "topic": "Барселона Саграда Фамілія парк Гуель Barcelona Sagrada Familia T-casual",
        "content": (
            "Путівник по Барселоні (Barcelona attractions & transport): Головний символ міста — базиліка "
            "Саграда Фамілія (квиток від 26 EUR, вхід строго за обраним часовим слотом). Парк Гуель також "
            "вимагає завчасного бронювання квитків (10 EUR), особливо на ранкові та вечірні години. "
            "Для поїздок містом найвигідніше купити картку T-casual на 10 поїздок у метро, автобусах і "
            "трамваях зони 1 приблизно за 12.55 EUR."
        ),
    },
    {
        "id": "doc_lowcost_luggage",
        "topic": "багаж ручна поклажа Ryanair Wizz Air лоукостери hand luggage rules",
        "content": (
            "Правила перевезення ручної поклажі у лоукостерах (Ryanair & Wizz Air luggage rules): "
            "У базовому тарифі Ryanair дозволена лише одна безкоштовна мала сумка розміром до 40x20x25 см, "
            "яка поміщається під сидіння спереду. У Wizz Air безкоштовна ручна поклажа має ліміт 40x30x20 см "
            "і вагу до 10 кг. Додаткову валізу на колесах (55x40x20 см, до 10 кг) можна взяти лише за умови "
            "оплати послуги Priority, інакше штраф біля гейту становить 45–70 EUR."
        ),
    },
    {
        "id": "doc_travel_insurance",
        "topic": "туристичне страхування Шенген медична страховка travel insurance Schengen",
        "content": (
            "Туристичне страхування для Шенгенської зони (Schengen travel insurance): Для поїздки до ЄС "
            "рекомендовано та часто обов'язково мати медичний страховий поліс із мінімальним покриттям "
            "30 000 EUR, що діє на всій території Шенгену. Поліс повинен покривати невідкладну медичну "
            "допомогу, госпіталізацію та медичну репатріацію. Базова страховка на 7 днів зазвичай коштує "
            "10–20 EUR, а опція без франшизи та покриття активного відпочинку додає 5–15 EUR."
        ),
    },
    {
        "id": "doc_tourist_safety",
        "topic": "безпека туристів кишенькові злодії екстрений номер 112 tourist safety",
        "content": (
            "Безпека туристів у великих містах Європи (Tourist safety tips in Europe): У туристичних центрах "
            "Парижа, Риму та Барселони найбільш поширеним ризиком є кишенькові крадіжки у метро, на вокзалах "
            "та біля популярних площ. Тримайте паспорт і резервну банківську картку у внутрішній кишені або "
            "сейфі готелю, а з собою носіть фотокопію документів у телефоні. Єдиний безкоштовний номер "
            "екстрених служб (поліція, швидка, пожежна) на всій території ЄС — 112."
        ),
    },
    {
        "id": "doc_tax_free",
        "topic": "Tax Free повернення ПДВ шопінг аеропорт VAT refund",
        "content": (
            "Повернення податку Tax Free у країнах ЄС (Tax Free VAT refund rules): Нерезиденти ЄС можуть "
            "повернути частину ПДВ (зазвичай 10–14% від суми покупки) за товари, які вивозяться за межі "
            "Євросоюзу в невикористаному стані. У Франції мінімальна сума чеку в одному магазині становить "
            "100.01 EUR, в Іспанії мінімального порогу немає, а в Італії — від 70 EUR. Перед реєстрацією "
            "багажу в аеропорту потрібно просканувати форму Tax Free (Global Blue / Planet) на митниці."
        ),
    },
    {
        "id": "doc_eu_trains",
        "topic": "потяги залізниця Європа TGV Eurail Interrail European trains",
        "content": (
            "Залізничні подорожі Європою (European trains, TGV, Eurail): Швидкісні потяги TGV у Франції, "
            "Frecciarossa в Італії та AVE в Іспанії з'єднують великі міста швидше, ніж авіаперельоти з "
            "урахуванням дороги до аеропорту. Купуючи квитки за 60–90 днів до поїздки, можна заощадити "
            "до 60% від стандартного тарифу. Для маршрутів із 4+ переїздами варто розглянути проїзний "
            "Eurail Pass, однак для швидкісних потягів часто потрібна платна резервація місця (10–20 EUR)."
        ),
    },
]


class SearchKnowledgeInput(BaseModel):
    """Validation schema for ChromaDB vector search."""

    query: str = Field(..., min_length=2, max_length=300, description="Search query for travel knowledge base.")
    top_k: int = Field(default=3, ge=1, le=5, description="Number of top relevant documents to retrieve.")


_collection_cache: chromadb.Collection | None = None


def get_knowledge_collection(persist_dir: str | None = None) -> chromadb.Collection:
    """Initialize and return a persistent ChromaDB collection populated with travel docs."""
    global _collection_cache
    if _collection_cache is not None and persist_dir is None:
        return _collection_cache

    target_dir = persist_dir or str(CHROMA_DIR)
    client = chromadb.PersistentClient(path=target_dir)
    collection = client.get_or_create_collection(name="travel_knowledge_base")

    existing_ids = set(collection.get()["ids"])
    missing_docs = [doc for doc in TRAVEL_DOCUMENTS if doc["id"] not in existing_ids]
    if missing_docs:
        collection.add(
            ids=[doc["id"] for doc in missing_docs],
            documents=[doc["content"] for doc in missing_docs],
            metadatas=[{"topic": doc["topic"]} for doc in missing_docs],
        )

    if persist_dir is None:
        _collection_cache = collection
    return collection


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str, top_k: int = 3) -> str:
    """Search the European travel vector knowledge base (ChromaDB) for visa, museum, transport,
    luggage, insurance, safety, Tax Free, and rail travel facts."""
    collection = get_knowledge_collection()
    results = collection.query(query_texts=[query], n_results=top_k)

    docs = results.get("documents", [[]])[0]
    ids = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not docs:
        return "У базі знань не знайдено релевантних документів."

    chunks = [
        f"[{idx}] ({doc_id}, distance={dist:.3f})\n{text}"
        for idx, (doc_id, text, dist) in enumerate(zip(ids, docs, distances), start=1)
    ]
    return "\n---\n".join(chunks)
