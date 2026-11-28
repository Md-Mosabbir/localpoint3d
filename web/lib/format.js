// Small helpers shared by the components.

export const scanLabel = (i) => `Scan ${String(i + 1).padStart(2, "0")}`; // no object name: the user doesn't know it yet

// "hurricane lamp" -> "Hurricane lamp" (the fact cards store names in lower case)
export const capitalise = (s) => s.charAt(0).toUpperCase() + s.slice(1);

export const percent = (p) => Math.round(p * 100);

export function prettyName(cls, cards) {
  return capitalise(cards[cls] ? cards[cls].name : cls.replace(/_/g, " "));
}

export const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
