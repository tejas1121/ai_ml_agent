import { Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { JobPage } from "./pages/JobPage";
import { NewRunPage } from "./pages/NewRunPage";
import { RunsPage } from "./pages/RunsPage";

export function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<NewRunPage />} />
        <Route path="/jobs/:jobId" element={<JobPage />} />
        <Route path="/runs" element={<RunsPage />} />
      </Routes>
    </Layout>
  );
}

export default App;
