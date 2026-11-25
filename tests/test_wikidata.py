from apollon.data.wikidata import commons_filename, parse_point, thumb_url


def test_parse_point_variants():
    assert parse_point("POINT(12.5 49.25)") == (49.25, 12.5)
    assert parse_point('"Point(-71.0 42.3)"^^<http://www.opengis.net/ont/geosparql#wktLiteral>') == (42.3, -71.0)
    assert parse_point("POINT(200 10)") is None
    assert parse_point("") is None


def test_commons_thumb_url():
    f = commons_filename("http://commons.wikimedia.org/wiki/Special:FilePath/Albert%20Einstein%20Head.jpg")
    assert f == "Albert_Einstein_Head.jpg"
    # md5("Albert_Einstein_Head.jpg") starts with "d3"
    assert thumb_url(f) == (
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d3/Albert_Einstein_Head.jpg/500px-Albert_Einstein_Head.jpg"
    )
    assert thumb_url("Map.svg") is None
