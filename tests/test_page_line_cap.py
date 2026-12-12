"""The opened Moment and its preview have separate limits, even on a busy stream."""

import pagekit


def test_opened_moment_returns_first_2000_lines_and_full_total(tmp_path):
    world = pagekit.build_world(tmp_path)
    try:
        wid = world.new_moments[0]
        with world.store.transaction() as conn:
            conn.execute("DELETE FROM messages WHERE window_id = ?", (wid,))
            # Reverse insertion order and tied times exercise both parts of the route's sort.
            conn.executemany(
                "INSERT INTO messages (window_id, message_id, rel_ms, speaker, text, emotes_json)"
                " VALUES (?, ?, ?, 's1', ?, '[]')",
                [(wid, f"fake-{1000 - i // 2:04}-{i % 2}", i // 2, f"line {i}") for i in range(2000, -1, -1)],
            )
        client = pagekit.client(world)
        opened = client.get(f"/api/v1/moments/{wid}/lines").json()
        assert opened["total"] == 2001
        assert [line["text"] for line in opened["lines"]] == [f"line {i}" for i in range(2000)]
        preview = client.get("/api/v1/world/previews", params={"ids": wid}).json()["moments"]
        assert len(preview[0]["lines"]) == 6
    finally:
        world.store.close()
