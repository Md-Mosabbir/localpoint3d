"use client";
import WhatIsIt from "./WhatIsIt";
import Chat from "./Chat";
import { FigmaIcon } from "./Icon";

// Right-hand panel with two tabs: "What is it?" and "AI chat".
export default function Inspector({ tab, onTab, scan, scanName, cards, unsureBelow, questions, chatKey }) {
  return (
    <section className="panel inspector" aria-label="Object inspector">
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === "what"} className={`tab ${tab === "what" ? "active" : ""}`} onClick={() => onTab("what")}>
          <FigmaIcon src="/icons/info.svg" /> What is it?
        </button>
        <button role="tab" aria-selected={tab === "chat"} className={`tab ${tab === "chat" ? "active" : ""}`} onClick={() => onTab("chat")}>
          <FigmaIcon src="/icons/chat.svg" /> AI chat
        </button>
      </div>
      {/* both tabs stay mounted (hidden when not active), so the chat keeps its messages when you switch */}
      <div className="tab-body" role="tabpanel" hidden={tab !== "what"}>
        <WhatIsIt key={chatKey} scan={scan} cards={cards} unsureBelow={unsureBelow} />
      </div>
      <div className="tab-body" role="tabpanel" hidden={tab !== "chat"}>
        <Chat key={chatKey} scan={scan} scanName={scanName} cards={cards} questions={questions} />
      </div>
    </section>
  );
}
