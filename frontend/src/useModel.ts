import { useEffect, useState } from "react";
import { api, ApiError, ModelStatus } from "./api";

/** Model status, fetched once per page. `error` is set when the backend is unreachable. */
export function useModel() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.model().then(setStatus).catch((e: ApiError) => setError(e.message));
  }, []);
  return { status, error };
}
