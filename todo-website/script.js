const addTaskButton = document.getElementById('add-task');
const taskList = document.getElementById('task-list');

addTaskButton.addEventListener('click', () => {
    const newTaskInput = document.getElementById('new-task');
    const newTask = newTaskInput.value;
    if (newTask) {
        const listItem = document.createElement('li');
        listItem.textContent = newTask;
        taskList.appendChild(listItem);
        const deleteButton = document.createElement("button");
        deleteButton.textContent = "Delete";
        deleteButton.addEventListener("click", () => { listItem.remove(); });
        listItem.appendChild(deleteButton);
        newTaskInput.value = '';
    }
});
