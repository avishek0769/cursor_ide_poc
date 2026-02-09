// Add Todo function
document.getElementById('addBtn').addEventListener('click', function() {
    var input = document.getElementById('todoInput');
    var todoText = input.value;
    if (todoText) {
        var li = document.createElement('li');
        li.textContent = todoText;
        var deleteButton = document.createElement('button');
        deleteButton.textContent = 'Delete';
        deleteButton.onclick = function() {
            deleteTodo(document.getElementById('todoList').children.length - 1);
        };
        li.appendChild(deleteButton);
        document.getElementById('todoList').appendChild(li);
        input.value = '';
    }
});

function deleteTodo(index) {
    const todoList = document.getElementById('todoList');
    todoList.removeChild(todoList.children[index]);
}
