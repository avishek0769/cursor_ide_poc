document.getElementById('addBtn').addEventListener('click', function() {
    var input = document.getElementById('todoInput');
    var todoText = input.value;
    if (todoText) {
        var li = document.createElement('li');
        li.textContent = todoText;
        document.getElementById('todoList').appendChild(li);
        input.value = '';
    }
});
function deleteTodo(index) { todos.splice(index, 1); renderTodos(); }
