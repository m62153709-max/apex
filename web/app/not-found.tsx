import Link from "next/link";
export default function NotFound() {
  return <div className="empty"><p>No such record in the current research outputs.</p><p><Link href="/">Return to Command Center</Link></p></div>;
}
