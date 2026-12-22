"use client";

import {
  AudioLines,
  BriefcaseBusiness,
  ChartNoAxesColumn,
  ClipboardCheck,
  FileSearch,
  Menu,
  MessageCircleQuestion,
  MessageSquareText,
  ScrollText,
  ShieldAlert,
  SlidersHorizontal,
  Star,
  X,
} from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { restore } from "@/lib/interview";
import { useOptions } from "@/lib/options";

const PRACTICE = [
  { href: "/", label: "Mock interview", icon: AudioLines },
  { href: "/job", label: "Job description", icon: BriefcaseBusiness },
  { href: "/star", label: "STAR answers", icon: Star },
  { href: "/pitch", label: "Self-introduction", icon: MessageSquareText },
  { href: "/ask", label: "Questions to ask", icon: MessageCircleQuestion },
  { href: "/guidelines", label: "How you are scored", icon: ScrollText },
];
const ABOUT = [{ href: "/evaluation", label: "Evaluation", icon: ChartNoAxesColumn }];
const DEVELOPER = [
  { href: "/lab", label: "Prompt lab", icon: SlidersHorizontal },
  { href: "/security", label: "Security lab", icon: ShieldAlert },
  { href: "/checks", label: "Hand checks", icon: ClipboardCheck },
  { href: "/kept", label: "Kept interviews", icon: FileSearch },
];

export function Frame({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const path = usePathname();
  const { options } = useOptions();

  useEffect(() => {
    void restore();
  }, []);

  const group = (label: string, links: typeof PRACTICE) => (
    <div className="nav-group" role="group" aria-label={label}>
      <div className="nav-label">{label}</div>
      {links.map(({ href, label: text, icon: Icon }) => (
        <Link
          key={href}
          href={href}
          onClick={() => setOpen(false)}
          aria-current={(href === "/" ? path === "/" : path.startsWith(href)) ? "page" : undefined}
        >
          <Icon size={18} aria-hidden />
          {text}
        </Link>
      ))}
    </div>
  );

  return (
    <div className="frame">
      <a className="skip" href="#main">
        Skip to the page
      </a>
      <nav className={open ? "nav open" : "nav"} aria-label="Pages">
        <div className="nav-top">
          <div className="nav-name">Interview practice</div>
          <button
            type="button"
            className="button quiet nav-toggle"
            aria-expanded={open}
            onClick={() => setOpen(!open)}
          >
            {open ? <X size={18} aria-hidden /> : <Menu size={18} aria-hidden />}
            Pages
          </button>
        </div>
        {group("Practice", PRACTICE)}
        {group("About the app", ABOUT)}
        {options?.developer && group("Developer", DEVELOPER)}
      </nav>
      <main className="page" id="main" tabIndex={-1}>
        {children}
      </main>
    </div>
  );
}
