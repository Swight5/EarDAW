const PATHS = {
  play: "M5 3.5v9l7.5-4.5z",
  pause: "M4.5 3.5h2.6v9H4.5zM8.9 3.5h2.6v9H8.9z",
  mic: "M8 1.8a2 2 0 0 0-2 2v3.8a2 2 0 0 0 4 0V3.8a2 2 0 0 0-2-2zM3.9 7.4h1.2a2.9 2.9 0 0 0 5.8 0h1.2a4.1 4.1 0 0 1-3.5 4v1.6h1.9v1.2H5.5V13h1.9v-1.6a4.1 4.1 0 0 1-3.5-4z",
  stop: "M4 4h8v8H4z",
  search: "M7 2.2a4.8 4.8 0 1 0 2.9 8.6l3 3 .9-.9-3-3A4.8 4.8 0 0 0 7 2.2zm0 1.3a3.5 3.5 0 1 1 0 7 3.5 3.5 0 0 1 0-7z",
  export: "M7.4 2h1.2v5.9l2-2 .9.9L8 10.3 4.5 6.8l.9-.9 2 2zM2.8 9.6H4v2.9h8V9.6h1.2v4.1H2.8z",
  close: "M4.2 3.3 8 7.1l3.8-3.8.9.9L8.9 8l3.8 3.8-.9.9L8 8.9l-3.8 3.8-.9-.9L7.1 8 3.3 4.2z",
  warn: "M8 2 15 14H1zM7.4 6.2v4h1.2v-4zm0 5v1.3h1.2v-1.3z",
  loop: "M4.6 4.4h5.8l-1.3-1.3.9-.9L12.8 5 10 7.8l-.9-.9 1.3-1.3H4.6a1.6 1.6 0 0 0-1.6 1.6v1H1.8v-1a2.8 2.8 0 0 1 2.8-2.8zm6.8 7.2H5.6l1.3 1.3-.9.9L3.2 11 6 8.2l.9.9-1.3 1.3h5.8A1.6 1.6 0 0 0 13 8.8v-1h1.2v1a2.8 2.8 0 0 1-2.8 2.8z",
  copy: "M5.4 1.8h7.8v9H11v3.4H2.8V5.2h2.6zm1.2 1.2v2.2H11v4.4h1V3zM4 6.4V13h5.8V6.4z",
};

export const Icon = ({ name }: { name: keyof typeof PATHS }) => (
  <svg className="icon" viewBox="0 0 16 16" aria-hidden="true">
    <path d={PATHS[name]} fillRule="evenodd" />
  </svg>
);
