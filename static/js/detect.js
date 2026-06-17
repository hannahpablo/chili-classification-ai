const imageInput =
    document.getElementById("imageInput");

const canvas =
    document.getElementById("canvas");

const ctx =
    canvas.getContext("2d");

const form =
    document.getElementById("detectForm");

const uploadBox =
    document.querySelector(
        ".upload-box"
    );

const canvasPlaceholder =
    document.getElementById(
        "canvasPlaceholder"
    );

const saveBtn =
    document.getElementById(
        "saveBtn"
    );

const historyList =
    document.getElementById(
        "historyList"
    );

let img = new Image();

let startX;
let startY;

let endX;
let endY;

let isDrawing = false;

/* ========================= */
/* LOAD HISTORY */
/* ========================= */

loadHistory();

/* ========================= */
/* IMAGE UPLOAD */
/* ========================= */

imageInput.addEventListener(
    "change",
    function (e) {

        const file =
            e.target.files[0];

        if (!file) return;

        const reader =
            new FileReader();

        reader.onload =
            function (event) {

                img.onload =
                    function () {

                        /* HIDE UPLOAD */

                        uploadBox.style.display =
                            "none";

                        /* HIDE PLACEHOLDER */

                        canvasPlaceholder.style.display =
                            "none";

                        /* CANVAS SIZE */

                        canvas.width =
                            img.width;

                        canvas.height =
                            img.height;

                        /* CLEAR */

                        ctx.clearRect(
                            0,
                            0,
                            canvas.width,
                            canvas.height
                        );

                        /* DRAW IMAGE */

                        ctx.drawImage(
                            img,
                            0,
                            0
                        );

                    };

                img.src =
                    event.target.result;

            };

        reader.readAsDataURL(file);

    }
);

/* ========================= */
/* ROI DRAWING */
/* ========================= */

canvas.addEventListener(
    "mousedown",
    function (e) {

        startX = e.offsetX;
        startY = e.offsetY;

        isDrawing = true;

    }
);

canvas.addEventListener(
    "mousemove",
    function (e) {

        if (!isDrawing) return;

        endX = e.offsetX;
        endY = e.offsetY;

        redrawCanvas();

    }
);

canvas.addEventListener(
    "mouseup",
    function () {

        isDrawing = false;

        updateROIInputs();

    }
);

/* ========================= */
/* REDRAW CANVAS */
/* ========================= */

function redrawCanvas() {

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    ctx.drawImage(
        img,
        0,
        0
    );

    const width =
        Math.abs(
            endX - startX
        );

    const height =
        Math.abs(
            endY - startY
        );

    const rectX =
        Math.min(
            startX,
            endX
        );

    const rectY =
        Math.min(
            startY,
            endY
        );

    /* ROI FILL */

    ctx.fillStyle =
        "rgba(239,68,68,0.25)";

    ctx.fillRect(
        rectX,
        rectY,
        width,
        height
    );

    /* ROI BORDER */

    ctx.strokeStyle =
        "#ef4444";

    ctx.lineWidth = 3;

    ctx.strokeRect(
        rectX,
        rectY,
        width,
        height
    );

}

/* ========================= */
/* UPDATE ROI */
/* ========================= */

function updateROIInputs() {

    let x =
        Math.min(
            startX,
            endX
        );

    let y =
        Math.min(
            startY,
            endY
        );

    let w =
        Math.abs(
            endX - startX
        );

    let h =
        Math.abs(
            endY - startY
        );

    /* MIN SIZE */

    if (w < 10 || h < 10) {

        alert(
            "ROI too small."
        );

        return;

    }

    /* SAVE VALUES */

    document.getElementById(
        "xInput"
    ).value =
        Math.round(x);

    document.getElementById(
        "yInput"
    ).value =
        Math.round(y);

    document.getElementById(
        "wInput"
    ).value =
        Math.round(w);

    document.getElementById(
        "hInput"
    ).value =
        Math.round(h);

}

/* ========================= */
/* FORM SUBMIT */
/* ========================= */

form.addEventListener(
    "submit",
    async function (e) {

        e.preventDefault();

        const statusText =
            document.getElementById(
                "statusText"
            );

        const predictionText =
            document.getElementById(
                "predictionText"
            );

        const confidenceText =
            document.getElementById(
                "confidenceText"
            );

        const gradcamPreview =
            document.getElementById(
                "gradcamPreview"
            );

        /* LOADING */

        statusText.innerText =
            "Processing...";

        predictionText.innerText =
            "---";

        confidenceText.innerText =
            "--%";

        gradcamPreview.innerHTML =
            "Generating GradCAM...";

        const formData =
            new FormData(form);

        try {

            const response =
                await fetch(
                    "/predict",
                    {
                        method: "POST",
                        body: formData
                    }
                );

            const data =
                await response.json();

            console.log(data);

            /* HANDLE ERROR */

            if (data.error) {

                statusText.innerText =
                    "Error";

                alert(data.error);

                return;

            }

            /* UPDATE RESULT */

            predictionText.innerText =
                data.label;

            confidenceText.innerText =
                `${data.confidence}%`;

            statusText.innerText =
                "Completed";

            /* SHOW GRADCAM */

            gradcamPreview.innerHTML = `

                <img
                    src="/${data.gradcam}?t=${new Date().getTime()}"
                    class="gradcam-image"
                >

            `;

        } catch (error) {

            console.error(error);

            statusText.innerText =
                "Error";

            gradcamPreview.innerHTML =
                "Prediction failed.";

        }

    }
);

/* ========================= */
/* SAVE RESULT */
/* ========================= */

saveBtn.addEventListener(
    "click",
    function () {

        const prediction =
            document.getElementById(
                "predictionText"
            ).innerText;

        const confidence =
            document.getElementById(
                "confidenceText"
            ).innerText;

        const gradcam =
            document.querySelector(
                ".gradcam-image"
            );

        if (
            prediction === "---"
        ) {

            alert(
                "Run detection first."
            );

            return;

        }

        const history =
            JSON.parse(
                localStorage.getItem(
                    "chili_history"
                )
            ) || [];

        history.unshift({

            prediction:
                prediction,

            confidence:
                confidence,

            image:
                gradcam
                    ? gradcam.src
                    : "",

            date:
                new Date().toLocaleString()

        });

        localStorage.setItem(

            "chili_history",

            JSON.stringify(history)

        );

        loadHistory();

    }
);

/* ========================= */
/* LOAD HISTORY */
/* ========================= */

function loadHistory() {

    const history =
        JSON.parse(
            localStorage.getItem(
                "chili_history"
            )
        ) || [];

    historyList.innerHTML = "";

    history
        .slice(0, 3)
        .forEach(item => {

            historyList.innerHTML += `

                <div class="history-item">

                    <img
                        src="${item.image}"
                    >

                    <div class="history-info">

                        <h3>
                            ${item.prediction}
                        </h3>

                        <p>
                            ${item.confidence}
                        </p>

                        <p>
                            ${item.date}
                        </p>

                    </div>

                </div>

            `;

        });

}

