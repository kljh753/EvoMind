from evomind.tools.catalog import get_paper, get_project


def test_get_project_returns_linked_paper():
    assert get_project(project_id="E17") == {"paper_id": "P19"}


def test_get_project_explains_missing_project():
    assert get_project(project_id="E99") == {
        "error": "project_not_found",
        "project_id": "E99",
        "message": "当前项目索引中查不到项目 E99，请核对项目 ID。",
    }


def test_get_paper_returns_first_author_for_linked_paper():
    project = get_project(project_id="E17")
    assert get_paper(paper_id=project["paper_id"]) == {"first_author": "林悦"}


def test_get_paper_explains_missing_paper():
    assert get_paper(paper_id="P99") == {
        "error": "paper_not_found",
        "paper_id": "P99",
        "message": "当前论文索引中查不到论文 P99，请核对论文 ID。",
    }
