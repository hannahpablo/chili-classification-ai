const historyGrid =
    document.getElementById(
        "historyGrid"
    );

const searchInput =
    document.getElementById(
        "searchInput"
    );

const sortSelect =
    document.getElementById(
        "sortSelect"
    );

/* ========================= */
/* LOAD */
/* ========================= */

loadHistory();

/* ========================= */
/* SEARCH */
/* ========================= */

searchInput.addEventListener(
    "input",
    loadHistory
);

/* ========================= */
/* SORT */
/* ========================= */

sortSelect.addEventListener(
    "change",
    loadHistory
);

/* ========================= */
/* LOAD FUNCTION */
/* ========================= */

function loadHistory() {

    let history =
        JSON.parse(
            localStorage.getItem(
                "chili_history"
            )
        ) || [];

    /* SEARCH */

    const query =
        searchInput.value
        .toLowerCase();

    history =
        history.filter(item =>
            item.prediction
            .toLowerCase()
            .includes(query)
        );

    /* SORT */

    if (
        sortSelect.value ===
        "oldest"
    ) {

        history.reverse();

    }

    /* CLEAR */

    historyGrid.innerHTML = "";

    /* EMPTY */

    if (history.length === 0) {

        historyGrid.innerHTML = `

            <p>
                No saved history found.
            </p>

        `;

        return;

    }

    /* RENDER */

    history.forEach((item,index)=>{

        historyGrid.innerHTML += `

            <div class="history-card">

                <img
                    src="${item.image}"
                >

                <div class="history-content">

                    <h2>
                        ${item.prediction}
                    </h2>

                    <p class="meta">
                        Confidence:
                        ${item.confidence}
                    </p>

                    <p class="meta">
                        ${item.date}
                    </p>

                    <div class="card-actions">

                        <button
                            class="delete-btn"
                            onclick="deleteHistory(${index})"
                        >

                            Delete

                        </button>

                    </div>

                </div>

            </div>

        `;

    });

}

/* ========================= */
/* DELETE */
/* ========================= */

function deleteHistory(index){

    let history =
        JSON.parse(
            localStorage.getItem(
                "chili_history"
            )
        ) || [];

    history.splice(index,1);

    localStorage.setItem(
        "chili_history",
        JSON.stringify(history)
    );

    loadHistory();

}