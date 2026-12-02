// The handful of stroke icons the UI needs, drawn inline so there is no icon dependency.

type IconProps = { className?: string };

function Svg({ className = "h-4 w-4", children }: IconProps & { children: React.ReactNode }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round"
      strokeLinejoin="round" className={className} aria-hidden="true">
      {children}
    </svg>
  );
}

export function CheckIcon(props: IconProps) {
  return <Svg {...props}><path d="M5 12.5l4.5 4.5L19 7.5" /></Svg>;
}

export function CrossIcon(props: IconProps) {
  return <Svg {...props}><path d="M6 6l12 12M18 6L6 18" /></Svg>;
}

export function BanIcon(props: IconProps) {
  return <Svg {...props}><circle cx="12" cy="12" r="8.5" /><path d="M6 18L18 6" /></Svg>;
}

export function DotIcon(props: IconProps) {
  return <Svg {...props}><circle cx="12" cy="12" r="3" /></Svg>;
}

export function SpinnerIcon({ className = "h-4 w-4" }: IconProps) {
  return <Svg className={`${className} animate-spin`}><path d="M12 3a9 9 0 1 0 9 9" /></Svg>;
}

export function DocIcon(props: IconProps) {
  return <Svg {...props}><path d="M7 3h7l4 4v14H7z" /><path d="M14 3v4h4M10 12h5M10 16h5" /></Svg>;
}

export function MicIcon(props: IconProps) {
  return <Svg {...props}><rect x="9" y="3" width="6" height="11" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3" /></Svg>;
}

export function KeyboardIcon(props: IconProps) {
  return <Svg {...props}><rect x="3" y="6" width="18" height="12" rx="2" /><path d="M7 10h.01M11 10h.01M15 10h.01M7 14h10" /></Svg>;
}

export function PlusIcon(props: IconProps) {
  return <Svg {...props}><path d="M12 5v14M5 12h14" /></Svg>;
}

export function PanelIcon(props: IconProps) {
  return <Svg {...props}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M15 4v16" /></Svg>;
}
