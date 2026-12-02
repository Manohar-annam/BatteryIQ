const charts = {};

const select = document.getElementById("batterySelect");

function setText(id, value) {

    document.getElementById(id).textContent = value;

}


async function getJSON(url) {

    const response = await fetch(url);

    if (!response.ok) {

        throw new Error("Unable to load data.");

    }

    return response.json();

}


async function initialise() {

    try {

        const cells = await getJSON("/api/cells");

        cells.forEach(cell => {

            const option = document.createElement("option");

            option.value = cell;

            option.textContent = cell;

            select.appendChild(option);

        });

        await loadBattery();

        await loadMetrics();

    } catch (error) {

        setText("errorMessage", error.message);

    }

}


async function loadBattery() {

    try {

        setText("errorMessage", "");

        const cell = select.value;

        if (!cell) return;

        const data = await getJSON(
            `/api/battery/${encodeURIComponent(cell)}`
        );

        setText("soh", `${data.soh}%`);

        setText(
            "predictedSoh",
            data.predicted_soh === null
                ? "Unavailable"
                : `${data.predicted_soh}%`
        );

        setText(
            "rul",
            data.rul === null
                ? "Unavailable"
                : `${data.rul} cycles`
        );

        setText(
            "temperature",
            `${data.temperature} °C`
        );

        setText(
            "capacity",
            `${data.capacity} Ah`
        );

        setText(
            "voltage",
            `${data.voltage} V`
        );

        setText("status", data.status);

        setText("cycle", data.cycle);

        document.getElementById("status").style.color =
            data.soh >= 90
                ? "#37e5a0"
                : data.soh >= 80
                    ? "#ffc857"
                    : "#ff7777";

        createChart(
            "capacityChart",
            data.history.cycles,
            [{
                label: "Capacity (Ah)",
                data: data.history.capacity,
                borderColor: "#37e5a0"
            }]
        );

        createChart(
            "healthChart",
            data.history.cycles,
            [
                {
                    label: "State of Health (%)",
                    data: data.history.soh,
                    borderColor: "#38bdf8"
                },
                {
                    label: "Demo EOL threshold",
                    data: data.history.cycles.map(() => 80),
                    borderColor: "#ff7777",
                    borderDash: [6, 5]
                }
            ]
        );

        createChart(
            "voltageChart",
            data.history.cycles,
            [
                {
                    label: "Maximum Voltage",
                    data: data.history.v_max,
                    borderColor: "#37e5a0"
                },
                {
                    label: "Minimum Voltage",
                    data: data.history.v_min,
                    borderColor: "#ffc857"
                }
            ]
        );

    } catch (error) {

        setText("errorMessage", error.message);

    }

}


function createChart(id, labels, datasets) {

    if (charts[id]) {

        charts[id].destroy();

    }

    charts[id] = new Chart(
        document.getElementById(id),
        {
            type: "line",

            data: {

                datasets: datasets.map(dataset => ({

                    ...dataset,

                    data: labels.map((cycle, index) => ({
                        x: cycle,
                        y: dataset.data[index]
                    })),

                    tension: 0.15,

                    pointRadius: 0,

                    borderWidth: 2

                }))

            },

            options: {

                responsive: true,

                maintainAspectRatio: false,

                interaction: {
                    mode: "nearest",
                    intersect: false
                },

                plugins: {

                    legend: {

                        labels: {
                            color: "#cbd5e1"
                        }

                    }

                },

                scales: {

                    x: {

                        type: "linear",

                        title: {
                            display: true,
                            text: "Recorded Cycle",
                            color: "#91a3ba"
                        },

                        ticks: {
                            color: "#91a3ba"
                        },

                        grid: {
                            color: "#243449"
                        }

                    },

                    y: {

                        ticks: {
                            color: "#91a3ba"
                        },

                        grid: {
                            color: "#243449"
                        }

                    }

                }

            }

        }
    );

}


async function loadMetrics() {

    const metrics = await getJSON("/api/metrics");

    let html = `
        <table>
            <thead>
                <tr>
                    <th>Target</th>
                    <th>Algorithm</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>R²</th>
                </tr>
            </thead>
            <tbody>
    `;

    for (const target of ["SOH", "RUL"]) {

        const result = metrics[target];

        for (const algorithm of [
            "Random Forest",
            "Linear Regression"
        ]) {

            const values = result[algorithm];

            if (!values) continue;

            html += `
                <tr>
                    <td>${target}</td>
                    <td>${algorithm}</td>
                    <td>${values.MAE}</td>
                    <td>${values.RMSE}</td>
                    <td>${values.R2}</td>
                </tr>
            `;

        }

    }

    html += "</tbody></table>";

    document.getElementById("metrics").innerHTML = html;

}


function downloadReport() {

    if (select.value) {

        window.location.href =
            `/api/report/${encodeURIComponent(select.value)}`;

    }

}


select.addEventListener("change", loadBattery);

initialise();