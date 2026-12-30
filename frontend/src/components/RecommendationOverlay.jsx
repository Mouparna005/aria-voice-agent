"use client";

import React, { useEffect } from "react";
import { X, ArrowUpRight, Sparkles, Layers } from "lucide-react";
import { env } from "@/util/constants/common";

function stripHtml(html) {
    if (!html) return "";
    return html
        .replace(/<[^>]*>/g, " ")
        .replace(/&nbsp;/gi, " ")
        .replace(/&amp;/gi, "&")
        .replace(/&lt;/gi, "<")
        .replace(/&gt;/gi, ">")
        .replace(/\s+/g, " ")
        .trim();
}

function extractSlug(targetLink) {
    const clean = (targetLink || "").split("?")[0].replace(/^\/+|\/+$/g, "");
    const parts = clean.split("/");
    return (parts[parts.length - 1] || "").toLowerCase();
}

export default function RecommendationOverlay({
    items = [],
    projects = [],
    industries = [],
    onSelect,
    onClose,
}) {
    useEffect(() => {
        if (!items || items.length === 0) return;
        const onKey = (e) => {
            if (e.key === "Escape" && onClose) onClose();
        };
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, [items, onClose]);

    if (!Array.isArray(items) || items.length === 0) {
        return null;
    }

    const isIndustriesOnly = items.every((it) => (it.target_link || "").includes("/industries/"));
    const headerTitle = isIndustriesOnly ? "Recommended Industries" : "Recommended Case Studies";

    const findCmsEntry = (targetLink) => {
        const slug = extractSlug(targetLink);
        if (!slug) return null;
        const list = (targetLink || "").includes("/industries/") ? industries : projects;
        if (!Array.isArray(list)) return null;
        return list.find((entry) => (entry?.slug || "").toLowerCase() === slug) || null;
    };

    return (
        <div
            role="dialog"
            aria-label={headerTitle}
            onClick={onClose}
            style={{
                position: "fixed",
                inset: 0,
                zIndex: 9990,
                background: "rgba(2, 6, 23, 0.72)",
                backdropFilter: "blur(8px)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                padding: "1.5rem",
            }}
        >
            <div
                onClick={(e) => e.stopPropagation()}
                style={{
                    width: "min(1100px, 94vw)",
                    maxHeight: "84vh",
                    background: "linear-gradient(160deg, rgba(15, 23, 42, 0.97) 0%, rgba(30, 41, 59, 0.96) 100%)",
                    border: "1px solid rgba(99, 102, 241, 0.35)",
                    borderRadius: "1.25rem",
                    boxShadow: "0 24px 70px rgba(0, 0, 0, 0.65), 0 0 40px rgba(99, 102, 241, 0.16)",
                    display: "flex",
                    flexDirection: "column",
                    overflow: "hidden",
                    color: "#f8fafc",
                }}
            >
                {/* Header */}
                <div
                    style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        padding: "1.1rem 1.5rem",
                        borderBottom: "1px solid rgba(255, 255, 255, 0.1)",
                        background: "rgba(99, 102, 241, 0.1)",
                    }}
                >
                    <div style={{ display: "flex", alignItems: "center", gap: "0.65rem" }}>
                        <div
                            style={{
                                width: "36px",
                                height: "36px",
                                borderRadius: "0.75rem",
                                background: "linear-gradient(135deg, #6366f1 0%, #3b82f6 100%)",
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "center",
                            }}
                        >
                            <Sparkles size={18} color="#ffffff" />
                        </div>
                        <div>
                            <div style={{ fontSize: "1.05rem", fontWeight: 700, letterSpacing: "-0.01em" }}>
                                {headerTitle}
                            </div>
                            <div style={{ fontSize: "0.78rem", color: "#94a3b8" }}>
                                Showing {items.length} curated {items.length === 1 ? "recommendation" : "recommendations"} — click any card to open
                            </div>
                        </div>
                    </div>

                    <button
                        type="button"
                        onClick={onClose}
                        aria-label="Close recommendations"
                        style={{
                            width: "34px",
                            height: "34px",
                            borderRadius: "0.6rem",
                            border: "1px solid rgba(255, 255, 255, 0.15)",
                            background: "rgba(255, 255, 255, 0.06)",
                            color: "#e2e8f0",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "center",
                            cursor: "pointer",
                        }}
                    >
                        <X size={18} />
                    </button>
                </div>

                {/* Card Grid */}
                <div
                    style={{
                        padding: "1.25rem 1.5rem 1.5rem",
                        overflowY: "auto",
                        display: "grid",
                        gridTemplateColumns: items.length === 1 ? "minmax(280px, 520px)" : "repeat(auto-fill, minmax(290px, 1fr))",
                        gap: "1rem",
                        justifyContent: items.length === 1 ? "center" : "stretch",
                    }}
                >
                    {items.map((item, idx) => {
                        const cms = findCmsEntry(item.target_link);
                        const title = cms?.title || cms?.name || item.title || "Case Study";
                        const rawDesc =
                            item.summary ||
                            stripHtml(cms?.business_need || cms?.description || cms?.short_description || "");
                        const description =
                            rawDesc.length > 175 ? `${rawDesc.slice(0, 172).trim()}...` : rawDesc;
                        const imagePath = cms?.image ? `${env.BACKEND_BASE_URL}${cms.image}` : "";
                        const badgeText = item.category || (isIndustriesOnly ? "Industry" : "Case Study");

                        return (
                            <div
                                key={`${item.target_link}-${idx}`}
                                role="button"
                                tabIndex={0}
                                onClick={() => onSelect && onSelect(item.target_link)}
                                onKeyDown={(e) => {
                                    if ((e.key === "Enter" || e.key === " ") && onSelect) {
                                        e.preventDefault();
                                        onSelect(item.target_link);
                                    }
                                }}
                                style={{
                                    background: "rgba(15, 23, 42, 0.72)",
                                    border: "1px solid rgba(148, 163, 184, 0.2)",
                                    borderRadius: "0.95rem",
                                    overflow: "hidden",
                                    display: "flex",
                                    flexDirection: "column",
                                    cursor: "pointer",
                                    transition: "transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease",
                                }}
                                onMouseEnter={(e) => {
                                    e.currentTarget.style.transform = "translateY(-3px)";
                                    e.currentTarget.style.borderColor = "rgba(99, 102, 241, 0.75)";
                                    e.currentTarget.style.boxShadow = "0 12px 28px rgba(79, 70, 229, 0.22)";
                                }}
                                onMouseLeave={(e) => {
                                    e.currentTarget.style.transform = "translateY(0)";
                                    e.currentTarget.style.borderColor = "rgba(148, 163, 184, 0.2)";
                                    e.currentTarget.style.boxShadow = "none";
                                }}
                            >
                                {/* Thumbnail / Visual Header */}
                                <div
                                    style={{
                                        position: "relative",
                                        height: "132px",
                                        background: "linear-gradient(135deg, #1e1b4b 0%, #0f172a 65%, #1e293b 100%)",
                                        display: "flex",
                                        alignItems: "center",
                                        justifyContent: "center",
                                        overflow: "hidden",
                                    }}
                                >
                                    {imagePath ? (
                                        <img
                                            src={imagePath}
                                            alt={title}
                                            loading="lazy"
                                            onError={(e) => {
                                                e.currentTarget.style.display = "none";
                                            }}
                                            style={{
                                                width: "100%",
                                                height: "100%",
                                                objectFit: "cover",
                                            }}
                                        />
                                    ) : (
                                        <Layers size={34} color="rgba(165, 180, 252, 0.45)" />
                                    )}
                                    <span
                                        style={{
                                            position: "absolute",
                                            top: "0.65rem",
                                            left: "0.65rem",
                                            padding: "0.2rem 0.55rem",
                                            borderRadius: "999px",
                                            background: "rgba(15, 23, 42, 0.85)",
                                            border: "1px solid rgba(99, 102, 241, 0.45)",
                                            color: "#c7d2fe",
                                            fontSize: "0.68rem",
                                            fontWeight: 600,
                                        }}
                                    >
                                        #{idx + 1} · {badgeText}
                                    </span>
                                </div>

                                {/* Body */}
                                <div
                                    style={{
                                        padding: "0.95rem 1rem 1rem",
                                        display: "flex",
                                        flexDirection: "column",
                                        flex: 1,
                                        gap: "0.45rem",
                                    }}
                                >
                                    <div
                                        style={{
                                            fontSize: "0.92rem",
                                            fontWeight: 700,
                                            lineHeight: 1.35,
                                            color: "#f8fafc",
                                        }}
                                    >
                                        {title}
                                    </div>

                                    {description && (
                                        <p
                                            style={{
                                                margin: 0,
                                                fontSize: "0.78rem",
                                                lineHeight: 1.5,
                                                color: "#cbd5e1",
                                                flex: 1,
                                            }}
                                        >
                                            {description}
                                        </p>
                                    )}

                                    <div
                                        style={{
                                            marginTop: "0.55rem",
                                            paddingTop: "0.55rem",
                                            borderTop: "1px solid rgba(255, 255, 255, 0.08)",
                                            display: "flex",
                                            alignItems: "center",
                                            justifyContent: "space-between",
                                            fontSize: "0.75rem",
                                            color: "#818cf8",
                                            fontWeight: 600,
                                        }}
                                    >
                                        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: "72%", color: "#94a3b8", fontWeight: 500 }}>
                                            {item.target_link}
                                        </span>
                                        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.2rem" }}>
                                            View <ArrowUpRight size={14} />
                                        </span>
                                    </div>
                                </div>
                            </div>
                        );
                    })}
                </div>
            </div>
        </div>
    );
}

