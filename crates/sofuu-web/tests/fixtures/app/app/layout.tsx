import "./globals.css";

export const metadata = { title: "Sofuu Test App", description: "sofuu-web integration fixture" };

export default function RootLayout({ children }: any) {
  return (
    <div className="shell">
      <header className="site-header">sofuu-web fixture</header>
      {children}
    </div>
  );
}
