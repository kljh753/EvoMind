"""用于离线练习的只读查询工具。"""

from dataclasses import dataclass

from .spec import ToolSpec

_PROJECT_PAPERS = {"E17": "P19"}
_FIRST_AUTHORS = {"P19": "林悦"}


@dataclass
class QueryIndex:
    projects: dict[str, str]
    authors: dict[str, str]

    def get_project(self, project_id: str) -> dict[str, str]:
        paper_id = self.projects.get(project_id)
        if paper_id is None:
            return {
                "error": "project_not_found",
                "project_id": project_id,
                "message": f"当前项目索引中查不到项目 {project_id}，请核对项目 ID。",
            }
        return {"paper_id": paper_id}

    def get_paper(self, paper_id: str) -> dict[str, str]:
        first_author = self.authors.get(paper_id)
        if first_author is None:
            return {
                "error": "paper_not_found",
                "paper_id": paper_id,
                "message": f"当前论文索引中查不到论文 {paper_id}，请核对论文 ID。",
            }
        return {"first_author": first_author}


DEFAULT_INDEX = QueryIndex(_PROJECT_PAPERS, _FIRST_AUTHORS)
get_project = DEFAULT_INDEX.get_project
get_paper = DEFAULT_INDEX.get_paper


def _partial_author(previous, request):
    prior = previous.call.request
    paper = previous.reply.result.get("paper_id")
    if prior.name == "get_project" and paper and request.arguments.get("paper_id") == paper:
        return f"已查到项目 {prior.arguments['project_id']} 关联论文 {paper}，但未能确认第一作者。"


def query_registry(index=DEFAULT_INDEX):
    return {
        "get_project": ToolSpec("project_id", index.get_project, "仅按已有项目编号查本地示范索引中的论文编号。", replay_safe=True),
        "get_paper": ToolSpec("paper_id", index.get_paper, "仅按已有论文编号查本地示范索引中的第一作者。", replay_safe=True,
                              partial_result=_partial_author),
    }
