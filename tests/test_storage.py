from neiro.storage import ChatStore


def test_create_chat_and_append_messages(tmp_path):
    store = ChatStore(tmp_path / "test.sqlite3")
    chat_id = store.create_chat()
    store.add_message(chat_id, "user", "Привет", ["photo.png"])
    store.add_message(chat_id, "assistant", "Здравствуйте!")
    messages = store.get_messages(chat_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["attachments"] == ["photo.png"]
    assert store.list_chats()[0]["title"] == "Привет"


def test_reset_preserves_chat_but_deletes_context(tmp_path):
    store = ChatStore(tmp_path / "test.sqlite3")
    chat_id = store.create_chat("Проверка")
    store.add_message(chat_id, "user", "текст")
    store.reset_chat(chat_id)
    assert store.get_messages(chat_id) == []
    assert store.list_chats()[0]["id"] == chat_id
    assert store.list_chats()[0]["title"] == "Новый чат"


def test_delete_chat(tmp_path):
    store = ChatStore(tmp_path / "test.sqlite3")
    chat_id = store.create_chat()
    store.add_message(chat_id, "user", "test")
    store.delete_chat(chat_id)
    assert all(chat["id"] != chat_id for chat in store.list_chats())
    assert store.get_messages(chat_id) == []
