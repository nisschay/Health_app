"use client";
import { createContext, useContext } from "react";

/** Where the dashboard is mounted, and whether it shows the made-up data anyone can open. */
export const ModeContext = createContext({ path: "/dashboard", demo: false });
export const useMode = () => useContext(ModeContext);
