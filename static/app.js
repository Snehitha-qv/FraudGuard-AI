
/* =====================================================
   FRAUDGUARD AI
   Bank Fraud Detection Dashboard
   Frontend JavaScript
===================================================== */

document.addEventListener("DOMContentLoaded", () => {

    // DOM ELEMENTS
    const fraudForm = document.getElementById("fraudForm");
    const predictBtn = document.getElementById("predictBtn");

    const apiStatus = document.getElementById("apiStatus");

    const emptyState = document.getElementById("emptyState");
    const resultState = document.getElementById("resultState");

    const resultBadge = document.getElementById("resultBadge");
    const riskValue = document.getElementById("riskValue");
    const riskCircle = document.getElementById("riskCircle");

    const decisionText = document.getElementById("decisionText");
    const latencyText = document.getElementById("latencyText");

    const reasonsList = document.getElementById("reasonsList");
    const reasonCount = document.getElementById("reasonCount");

    const shapList = document.getElementById("shapList");

    const thresholdValue = document.getElementById("thresholdValue");

    const historyBody = document.getElementById("historyBody");
    const clearHistoryBtn = document.getElementById("clearHistory");

    // DASHBOARD STATISTICS
    const datasetSize = document.getElementById("datasetSize");
    const recallMetric = document.getElementById("recallMetric");
    const fprMetric = document.getElementById("fprMetric");
    const aucMetric = document.getElementById("aucMetric");

    // CUSTOMER INPUTS
    const deviceTypeInput = document.getElementById("device_type");
    const networkTypeInput = document.getElementById("network_type");
    const accountDateInput = document.getElementById("account_creation_date");

    // API ENDPOINTS
    const API = {
        health: "/api/health",
        stats: "/api/stats",
        predict: "/api/predict"
    };

    // LOCAL STORAGE
    const HISTORY_KEY = "fraudguard_history";

    // =================================================
    // SIMULATED RISK SCORE MAPPINGS
    // =================================================

    // These are illustrative prototype mappings.
    // They are NOT actual device security assessments.

    const DEVICE_RISK_MAPPING = {
        regular: 0.20,
        new: 0.45,
        shared: 0.65,
        unknown: 0.80
    };

    const NETWORK_RISK_MAPPING = {
        home: 0.20,
        mobile: 0.25,
        public: 0.55,
        vpn: 0.65,
        unknown: 0.40
    };

    // HELPER: Format percentage
    function formatPercentage(value) {

        if (value === undefined || value === null || value === "") {
            return "--";
        }

        const number = Number(value);

        if (!Number.isFinite(number)) return "--";

        return `${(number * 100).toFixed(2)}%`;
    }

    // HELPER: Format number
    function formatNumber(value) {

        const number = Number(value);

        return Number.isFinite(number)
            ? number.toLocaleString("en-IN")
            : "--";
    }

    // =================================================
    // ACCOUNT AGE CALCULATION
    // =================================================

    function getAccountAgeDays() {

        const dateValue = accountDateInput.value;

        if (!dateValue) {
            throw new Error("Please enter your account opening date.");
        }

        const parts = dateValue.split("-").map(Number);

        if (parts.length !== 3 || parts.some(Number.isNaN)) {
            throw new Error("Please enter a valid account opening date.");
        }

        const [year, month, day] = parts;

        const openingDate = Date.UTC(year, month - 1, day);

        const today = new Date();

        const todayDate = Date.UTC(
            today.getFullYear(),
            today.getMonth(),
            today.getDate()
        );

        if (openingDate > todayDate) {
            throw new Error("Account opening date cannot be in the future.");
        }

        const ageDays = Math.floor(
            (todayDate - openingDate) / (1000 * 60 * 60 * 24)
        );

        // The existing model expects account age >= 1.
        return Math.max(1, ageDays);
    }

    // Set maximum account opening date to today.
    function setAccountDateLimit() {

        if (!accountDateInput) return;

        const today = new Date();

        const year = today.getFullYear();
        const month = String(today.getMonth() + 1).padStart(2, "0");
        const day = String(today.getDate()).padStart(2, "0");

        accountDateInput.max = `${year}-${month}-${day}`;
    }

    // =================================================
    // API HEALTH CHECK
    // =================================================

    async function checkAPI() {

        try {

            const response = await fetch(API.health);
            const data = await response.json();

            if (!response.ok || !data.model_loaded) {
                throw new Error("Model unavailable");
            }

            apiStatus.innerHTML =
                '<span class="status-dot"></span> API Online';

            apiStatus.classList.remove("offline");
            apiStatus.classList.add("online");

        } catch (error) {

            apiStatus.innerHTML =
                '<span class="status-dot"></span> API Offline';

            apiStatus.classList.remove("online");
            apiStatus.classList.add("offline");

            console.error("API health check:", error);
        }
    }

    // =================================================
    // LOAD DASHBOARD STATISTICS
    // =================================================

    async function loadStatistics() {

        try {

            const response = await fetch(API.stats);
            const data = await response.json();

            if (!response.ok) {
                throw new Error("Unable to load statistics");
            }

            const metrics = data.metrics || {};

            datasetSize.textContent = formatNumber(
                metrics.dataset_rows ??
                metrics.dataset_size ??
                metrics.total_rows
            );

            recallMetric.textContent = formatPercentage(
                metrics.recall ??
                metrics.fraud_recall
            );

            fprMetric.textContent = formatPercentage(
                metrics.false_positive_rate ??
                metrics.fpr
            );

            const auc = metrics.roc_auc ??
                        metrics.roc_auc_score;

            aucMetric.textContent = auc !== undefined
                ? Number(auc).toFixed(4)
                : "--";

        } catch (error) {

            console.error("Statistics error:", error);

        }
    }

    // =================================================
    // GET CUSTOMER TRANSACTION DATA
    // =================================================

    function getTransactionData() {

        const deviceType = deviceTypeInput.value;
        const networkType = networkTypeInput.value;

        const deviceRisk = DEVICE_RISK_MAPPING[deviceType];
        const ipRisk = NETWORK_RISK_MAPPING[networkType];

        if (deviceRisk === undefined || ipRisk === undefined) {
            throw new Error("Please select valid device and network options.");
        }

        return {

            amount: Number(
                document.getElementById("amount").value
            ),

            hour: Number(
                document.getElementById("hour").value
            ),

            day_of_week: Number(
                document.getElementById("day_of_week").value
            ),

            transaction_type:
                document.getElementById("transaction_type").value,

            merchant_category:
                document.getElementById("merchant_category").value,

            country:
                document.getElementById("country").value,

            // Internally generated simulated scores
            device_risk_score: deviceRisk,

            ip_risk_score: ipRisk,

            // Automatically calculated from opening date
            account_age_days: getAccountAgeDays(),

            transactions_last_24h: Number(
                document.getElementById("transactions_last_24h").value
            )
        };
    }

    // =================================================
    // LOADING STATE
    // =================================================

    function setLoading(loading) {

        predictBtn.disabled = loading;

        predictBtn.innerHTML = loading
            ? "Analyzing Transaction..."
            : 'Analyze Transaction <span>→</span>';
    }

    // =================================================
    // DISPLAY ERROR
    // =================================================

    function showError(message) {

        emptyState.classList.remove("hidden");
        resultState.classList.add("hidden");

        emptyState.querySelector("h3").textContent =
            "Analysis unsuccessful";

        emptyState.querySelector("p").textContent = message;
    }

    // =================================================
    // DISPLAY PREDICTION
    // =================================================

    function displayResult(data) {

        emptyState.classList.add("hidden");
        resultState.classList.remove("hidden");

        const probability = Number(data.risk_percentage);

        if (!Number.isFinite(probability)) {
            showError("The server returned an invalid risk probability.");
            return;
        }

        const isFraud = Boolean(data.fraud);

        // RISK SCORE
        riskValue.textContent =
            `${probability.toFixed(2)}%`;

        riskCircle.style.setProperty(
            "--risk",
            `${Math.min(100, Math.max(0, probability))}%`
        );

        // DECISION
        if (isFraud) {

            decisionText.textContent = "SUSPICIOUS TRANSACTION";

            decisionText.className =
                "decision-text high-risk";

            resultBadge.textContent = "High Risk";

            resultBadge.className = "pill danger";

        } else {

            decisionText.textContent = "LOW RISK TRANSACTION";

            decisionText.className =
                "decision-text low-risk";

            resultBadge.textContent = "Low Risk";

            resultBadge.className = "pill success";
        }

        // LATENCY
        latencyText.textContent =
            `Inference latency: ${data.latency_ms} ms`;

        // THRESHOLD
        thresholdValue.textContent =
            formatPercentage(data.threshold);

        // RISK INDICATORS
        displayReasons(data.reasons || []);

        // SHAP EXPLANATION
        displaySHAP(data.shap || []);
    }

    // =================================================
    // DISPLAY RISK INDICATORS
    // =================================================

    function displayReasons(reasons) {

        reasonsList.innerHTML = "";

        reasonCount.textContent =
            `${reasons.length} indicators`;

        if (reasons.length === 0) {

            const li = document.createElement("li");

            li.textContent =
                "No predefined risk indicators were triggered.";

            reasonsList.appendChild(li);

            return;
        }

        reasons.forEach(reason => {

            const li = document.createElement("li");

            li.className =
                `reason-item ${reason.severity || "low"}`;

            li.textContent = reason.text;

            reasonsList.appendChild(li);

        });
    }

    // =================================================
    // DISPLAY SHAP EXPLANATION
    // =================================================

    function displaySHAP(shapData) {

        shapList.innerHTML = "";

        if (shapData.length === 0) {

            shapList.textContent =
                "SHAP explanation is currently unavailable.";

            return;
        }

        shapData.forEach(item => {

            const row = document.createElement("div");

            row.className = "shap-item";

            const feature = document.createElement("span");

            feature.textContent = item.feature;

            const direction = document.createElement("span");

            direction.textContent = item.direction;

            direction.className =
                item.contribution > 0
                    ? "shap-positive"
                    : "shap-negative";

            row.appendChild(feature);
            row.appendChild(direction);

            shapList.appendChild(row);

        });
    }

    // =================================================
    // SAVE TRANSACTION HISTORY
    // =================================================

    function saveHistory(transaction, result) {

        let history = getHistory();

        const record = {

            time: new Date().toLocaleString("en-IN"),

            amount: transaction.amount,

            risk: result.risk_percentage,

            decision: result.fraud
                ? "Suspicious"
                : "Low Risk",

            latency: result.latency_ms
        };

        history.unshift(record);

        // Keep latest 20 transactions
        history = history.slice(0, 20);

        try {

            localStorage.setItem(
                HISTORY_KEY,
                JSON.stringify(history)
            );

        } catch (error) {

            console.error("Unable to save history:", error);

        }

        displayHistory();
    }

    // =================================================
    // GET HISTORY
    // =================================================

    function getHistory() {

        try {

            const history = JSON.parse(
                localStorage.getItem(HISTORY_KEY) || "[]"
            );

            return Array.isArray(history) ? history : [];

        } catch (error) {

            return [];

        }
    }

    // =================================================
    // DISPLAY HISTORY
    // =================================================

    function displayHistory() {

        const history = getHistory();

        historyBody.innerHTML = "";

        if (history.length === 0) {

            const row = document.createElement("tr");

            const cell = document.createElement("td");

            cell.colSpan = 5;

            cell.className = "empty-table";

            cell.textContent =
                "No transactions scored yet.";

            row.appendChild(cell);

            historyBody.appendChild(row);

            return;
        }

        history.forEach(item => {

            const row = document.createElement("tr");

            const values = [

                item.time,

                `₹${formatNumber(item.amount)}`,

                `${Number(item.risk).toFixed(2)}%`,

                item.decision,

                `${item.latency} ms`

            ];

            values.forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value;

                row.appendChild(cell);

            });

            historyBody.appendChild(row);

        });
    }

    // =================================================
    // CLEAR HISTORY
    // =================================================

    clearHistoryBtn.addEventListener("click", () => {

        const confirmed = confirm(
            "Are you sure you want to clear transaction history?"
        );

        if (confirmed) {

            localStorage.removeItem(HISTORY_KEY);

            displayHistory();

        }
    });

    // =================================================
    // FORM SUBMISSION
    // =================================================

    fraudForm.addEventListener("submit", async (event) => {

        event.preventDefault();

        if (!fraudForm.reportValidity()) {
            return;
        }

        let transaction;

        try {

            transaction = getTransactionData();

        } catch (error) {

            showError(error.message);

            return;
        }

        setLoading(true);

        try {

            const response = await fetch(API.predict, {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(transaction)

            });

            const data = await response.json();

            if (!response.ok) {

                throw new Error(
                    data.error || "Prediction failed."
                );
            }

            // UPDATE DASHBOARD
            displayResult(data);

            // SAVE HISTORY
            saveHistory(transaction, data);

        } catch (error) {

            console.error("Prediction error:", error);

            showError(error.message);

        } finally {

            setLoading(false);

        }

    });

    // =================================================
    // INITIALIZE DASHBOARD
    // =================================================

    setAccountDateLimit();

    checkAPI();

    loadStatistics();

    displayHistory();

});
