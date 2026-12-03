/** State shapes shared by the dashboard page and its parts. */

export const ACTIVE_JOB_KEY = "health-app.active-job";
export type ChatRole = "user" | "assistant" | "system";

export type ChatMessage = {
  id: string;
  role: ChatRole;
  content: string;
  createdAt: number;
  isLoading?: boolean;
};

