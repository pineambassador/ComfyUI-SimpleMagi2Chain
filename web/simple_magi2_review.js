import {app} from "/scripts/app.js";
import {api} from "/scripts/api.js";

const NODE_NAMES = new Set([
    "SimpleMagi2DirectEditPreview",
    "SimpleMagi2ChainAssemble",
    "SimpleMagi2ChainSegmentSave",
]);
const mounted = new Set();
let pollTimer = null;

function nodeType(node) {
    return node?.comfyClass ?? node?.type ?? "";
}

function nodes() {
    return app.graph?._nodes ?? [];
}

function findNode(data) {
    const exact = app.graph?.getNodeById?.(data?.node_id);
    if (NODE_NAMES.has(nodeType(exact))) return exact;
    const execution = app.graph?.getNodeById?.(data?.execution_id);
    if (NODE_NAMES.has(nodeType(execution))) return execution;
    return nodes().find((node) => NODE_NAMES.has(nodeType(node))) ?? null;
}

function mediaKey(item, revision = "") {
    if (!item?.filename) return "";
    return [item.type ?? "output", item.subfolder ?? "", item.filename, revision].join("|");
}

function mediaUrl(item, revision = "") {
    if (!item?.filename) return "";
    const query = new URLSearchParams({
        filename: item.filename,
        subfolder: item.subfolder ?? "",
        type: item.type ?? "output",
        v: String(revision),
    });
    return api.apiURL(`/view?${query}`);
}

function loadMedia(node, item, revision = "") {
    const key = mediaKey(item, revision);
    if (!key || node._simpleMagi2MediaKey === key) return false;
    node._simpleMagi2MediaKey = key;
    node._simpleMagi2Video.src = mediaUrl(item, revision);
    node._simpleMagi2Video.load();
    return true;
}

function style(element, values) {
    Object.assign(element.style, values);
    return element;
}

function showExecutionOutput(data) {
    const nodeId = data?.display_node ?? data?.node ?? data?.node_id ?? data?.execution_id;
    const node = app.graph?.getNodeById?.(nodeId);
    if (!node || !NODE_NAMES.has(nodeType(node))) return;
    if (!node._simpleMagi2Mounted) mount(node);

    const output = data?.output ?? data ?? {};
    const videos = output.videos ?? output.gifs ?? [];
    const item = videos.at?.(-1) ?? videos[videos.length - 1];
    if (!item?.filename) return;

    loadMedia(node, item, `executed:${data?.prompt_id ?? ""}:${Date.now()}`);
    const isFinal = nodeType(node) === "SimpleMagi2ChainAssemble";
    node._simpleMagi2Title.textContent = isFinal ? "Final MAGI-2 video" : "Generated MAGI-2 preview";
    node._simpleMagi2Badge.textContent = isFinal ? "final assembled video" : "video preview";
    const text = Array.isArray(output.text) ? output.text.join("\n") : output.text;
    node._simpleMagi2Status.textContent = text || "Video ready.";
}

function resolveReview(data) {
    const node = findNode(data);
    if (!node?._simpleMagi2Mounted) return;
    if (data.final_video) {
        loadMedia(node, data.final_video, `final:${data.token ?? ""}`);
        node._simpleMagi2Badge.textContent = "final assembled video";
    }
    node._simpleMagi2Status.textContent = data.status ?? "Resolved.";
}

function mount(node) {
    if (nodeType(node) === "SimpleMagi2ChainSegmentSave" &&
        node.widgets?.find((w) => w.name === "show_preview")?.value !== true) return;
    if (!node || node._simpleMagi2Mounted) return;
    node._simpleMagi2Mounted = true;

    const root = style(document.createElement("section"), {
        display: "flex", flexDirection: "column", gap: "8px",
        width: "100%", height: "100%", boxSizing: "border-box",
        padding: "8px", color: "#ddd", background: "#202124",
        borderRadius: "7px", overflow: "hidden",
    });
    for (const event of ["pointerdown", "pointerup", "click", "dblclick", "wheel"])
        root.addEventListener(event, (v) => v.stopPropagation());

    const header = style(document.createElement("div"), {
        display: "flex", justifyContent: "space-between", gap: "8px", fontWeight: "700",
    });
    const title = document.createElement("span");
    title.textContent = nodeType(node) === "SimpleMagi2ChainAssemble"
        ? "Waiting for final assembled MAGI-2 video"
        : "Waiting for MAGI-2 preview";
    const badge = document.createElement("span");
    badge.textContent = "preview";
    badge.style.color = "#9fb7e9";
    header.append(title, badge);

    const video = style(document.createElement("video"), {
        display: "block", width: "100%", minHeight: "220px",
        maxHeight: "520px", background: "#080808", objectFit: "contain", borderRadius: "5px",
    });
    video.controls = true;
    video.playsInline = true;
    video.preload = "metadata";

    const status = style(document.createElement("div"), {
        minHeight: "20px", color: "#aeb7c8", whiteSpace: "pre-wrap",
    });
    status.textContent = "Video will appear here when finished.";

    root.append(header, video, status);
    const widget = node.addDOMWidget("simple_magi2_review", "simple-magi2-review", root, {
        serialize: false, hideOnZoom: false, getMinHeight: () => 360,
    });
    widget.serialize = false;

    node._simpleMagi2Title = title;
    node._simpleMagi2Badge = badge;
    node._simpleMagi2Video = video;
    node._simpleMagi2Status = status;
    node.setSize?.([Math.max(node.size?.[0] ?? 520, 520), Math.max(node.size?.[1] ?? 480, 480)]);
    mounted.add(node);

    const removed = node.onRemoved;
    node.onRemoved = function () {
        mounted.delete(this);
        if (!mounted.size && pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
        }
        return removed?.apply(this, arguments);
    };
}

api.addEventListener("simple_magi2_chain_review_resolved", (event) => resolveReview(event.detail));
api.addEventListener("executed", (event) => showExecutionOutput(event.detail));

app.registerExtension({
    name: "simple_magi2_chain.review",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_NAMES.has(nodeData.name)) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            setTimeout(() => mount(this), 0);
            return result;
        };
    },
    async nodeCreated(node) {
        if (NODE_NAMES.has(nodeType(node))) mount(node);
    },
    async afterConfigureGraph() {
        for (const node of nodes()) if (NODE_NAMES.has(nodeType(node))) mount(node);
    },
});
