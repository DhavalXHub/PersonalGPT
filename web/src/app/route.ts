import { useEffect, useState } from "react";

export type Route =
  | { screen: "ask"; conversationId: string | null }
  | { screen: "files" }
  | { screen: "memory" }
  | { screen: "forge" }
  | { screen: "settings" };

export function parseRoute(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/");
  if (parts[0] === "settings" || parts[0] === "files" || parts[0] === "memory" || parts[0] === "forge") return { screen: parts[0] };
  return { screen: "ask", conversationId: parts[0] === "ask" && parts[1] ? parts[1] : null };
}

export function routeHash(route: Route): string {
  if (route.screen !== "ask") return `#/${route.screen}`;
  return route.conversationId ? `#/ask/${route.conversationId}` : "#/ask";
}

export function navigate(route: Route): void {
  window.location.hash = routeHash(route);
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseRoute(window.location.hash));
  useEffect(() => {
    const onChange = () => {
      setRoute(parseRoute(window.location.hash));
    };
    window.addEventListener("hashchange", onChange);
    return () => {
      window.removeEventListener("hashchange", onChange);
    };
  }, []);
  return route;
}
