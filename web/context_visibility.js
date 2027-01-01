import { app } from "../../scripts/app.js";

const NODE_NAME = "SimpleMagi2ChainContext";

function widget(node, name) {
    return node?.widgets?.find((item) => item?.name === name);
}

function setWidgetVisible(item, visible) {
    if (!item) return;
    if (!visible && !item._simpleMagi2Hidden) {
        item._simpleMagi2Hidden = true;
        item.hidden = true;
        item.options ??= {};
        item.options.hidden = true;
        if (!window.LiteGraph?.vueNodesMode) {
            item._simpleMagi2ComputeSize = item.computeSize;
            item._simpleMagi2Draw = item.draw;
            item.computeSize = () => [0, -4];
            item.draw = () => {};
        }
        if (item.element) item.element.style.display = "none";
    } else if (visible && item._simpleMagi2Hidden) {
        item._simpleMagi2Hidden = false;
        item.hidden = false;
        item.options ??= {};
        item.options.hidden = false;
        if (!window.LiteGraph?.vueNodesMode) {
            if (item._simpleMagi2ComputeSize === undefined) delete item.computeSize;
            else item.computeSize = item._simpleMagi2ComputeSize;
            if (item._simpleMagi2Draw === undefined) delete item.draw;
            else item.draw = item._simpleMagi2Draw;
            delete item._simpleMagi2ComputeSize;
            delete item._simpleMagi2Draw;
        }
        if (item.element) item.element.style.display = "";
    }
}

function refresh(node) {
    const contextType = widget(node, "context_type");
    if (!contextType) return;
    const mode = String(contextType.value || "masked_av");
    const isCut = mode === "clean_cut";
    setWidgetVisible(widget(node, "context_frames"), !isCut);
    setWidgetVisible(widget(node, "audio_context_frames"), mode === "video");
    setWidgetVisible(widget(node, "audio_feather_ticks"), ["masked_av", "composed_av"].includes(mode));
    setWidgetVisible(widget(node, "composed_memory"), mode === "composed_av");
    setWidgetVisible(widget(node, "keystone"), ["masked_av", "composed_av"].includes(mode));

    const computed = node.computeSize?.();
    if (computed && node.setSize) {
        node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), computed[1]]);
    }
    node.setDirtyCanvas?.(true, true);
}

function mount(node) {
    if (!node || node.comfyClass !== NODE_NAME || node._simpleMagi2ContextVisibility) return;
    node._simpleMagi2ContextVisibility = true;
    const contextType = widget(node, "context_type");
    if (!contextType) return;
    const originalCallback = contextType.callback;
    contextType.callback = function () {
        const result = originalCallback?.apply(this, arguments);
        queueMicrotask(() => refresh(node));
        return result;
    };
    queueMicrotask(() => refresh(node));
}

app.registerExtension({
    name: "SimpleMagi2Chain.contextVisibility",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            queueMicrotask(() => mount(this));
            return result;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configured?.apply(this, arguments);
            queueMicrotask(() => {
                mount(this);
                refresh(this);
            });
            return result;
        };
    },
    async nodeCreated(node) {
        mount(node);
    },
    async afterConfigureGraph() {
        for (const node of app.graph?._nodes ?? []) mount(node);
    },
});
